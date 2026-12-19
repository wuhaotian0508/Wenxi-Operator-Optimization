"""Resident OM execution of the original F210 LSTM weights on the NPU.

Sequence-length inputs preserve bidirectional recurrence when padding to a
compiled bucket. This backend is opt-in and rejects uncovered shapes.
"""

import json
from pathlib import Path
import torch
import numpy as np
from torch import nn
from .acl_model import OmModel


def chunked_bidirectional(value, chunk_steps, run_direction):
    """Carry recurrence across chunks in both directions, preserving full context."""
    reverse_index = torch.arange(value.shape[1] - 1, -1, -1).to(value.device)
    outputs, hidden, cell = [], [], []
    for direction in [0, 1]:
        sequence = value if direction == 0 else value.index_select(1, reverse_index)
        state = None
        pieces = []
        for chunk in sequence.split(chunk_steps, dim=1):
            output, state = run_direction(chunk, direction, state)
            pieces.append(output)
        output = torch.cat(pieces, dim=1)
        if direction == 1:
            output = output.index_select(1, reverse_index)
        outputs.append(output)
        hidden.append(state[0])
        cell.append(state[1])
    return torch.cat(outputs, dim=-1), (
        torch.cat(hidden, dim=0),
        torch.cat(cell, dim=0),
    )


class LstmKernelPool:
    def __init__(self, manifest, *, allow_unvalidated=False):
        manifest = Path(manifest).resolve()
        self.spec = json.loads(manifest.read_text())
        if (
            self.spec.get("buckets")
            and self.spec.get("validation_status") != "passed"
            and not allow_unvalidated
        ):
            raise ValueError(
                "Additional OM buckets have not passed numerical validation"
            )
        self.dtype = (
            torch.float16 if self.spec.get("dtype", "fp32") == "fp16" else torch.float32
        )
        self.kernels = {}
        self.zeros = {}
        self.lengths = {}
        self.host_zeros = {}
        self.buckets = {}
        self.calls = {}
        for role in ["temporal", "band"]:
            entries = [self.spec[role], *self.spec.get("buckets", {}).get(role, [])]
            unique = {
                (int(item["batch"]), int(item["steps"])): item for item in entries
            }
            self.buckets[role] = []
            for item in unique.values():
                path = Path(item["path"])
                if not path.is_absolute():
                    path = manifest.parent / path
                item["path"] = str(path.resolve())
                kernel = OmModel(path, manage_runtime=False)
                self.buckets[role].append((item, kernel))
            self.buckets[role].sort(
                key=lambda pair: pair[0]["batch"] * pair[0]["steps"]
            )
            largest = self.buckets[role][-1]
            self.spec[role], self.kernels[role] = largest

    def select(self, role, batch, steps):
        for item, kernel in self.buckets[role]:
            if item["batch"] >= batch and item["steps"] >= steps:
                return item, kernel
        return self.buckets[role][-1]

    def close(self):
        for entries in self.buckets.values():
            for _, kernel in entries:
                kernel.close()


class OmLSTM(nn.Module):
    def __init__(self, original, pool, role):
        super().__init__()
        if (
            original.input_size,
            original.hidden_size,
            original.num_layers,
            original.batch_first,
            original.bidirectional,
            original.proj_size,
        ) != (128, 256, 1, True, True, 0):
            raise ValueError(
                "OM LSTM requires the original F210 128/256 bidirectional layer"
            )
        self.pool, self.role = pool, role
        device = original.weight_ih_l0.device
        weights, recurrent, biases = [], [], []
        order = torch.tensor([0, 3, 1, 2])
        state = {
            key: value.detach().cpu().float()
            for key, value in original.state_dict().items()
        }

        def reorder(value):
            return value.reshape(4, 256, -1).index_select(0, order).reshape(value.shape)

        for suffix in ["", "_reverse"]:
            weights.append(reorder(state["weight_ih_l0" + suffix]))
            recurrent.append(reorder(state["weight_hh_l0" + suffix]))
            biases.append(
                torch.cat(
                    [
                        reorder(state["bias_ih_l0" + suffix]),
                        reorder(state["bias_hh_l0" + suffix]),
                    ]
                )
            )
        for name, values in [
            ("weight", weights),
            ("recurrent", recurrent),
            ("bias", biases),
        ]:
            packed = torch.stack(values)
            setattr(self, "host_" + name, packed.numpy().copy())
            self.register_buffer(name, packed.to(device=device, dtype=pool.dtype))

    def forward(self, value, hx=None):
        if hx is not None:
            raise ValueError("F210 OM LSTM currently requires zero initial states")
        batch, steps, _ = value.shape
        spec, kernel = self.pool.select(self.role, batch, steps)
        capacity_batch, capacity_steps = spec["batch"], spec["steps"]
        if self.role == "band" and batch > capacity_batch:
            pieces = [
                self.forward(chunk) for chunk in value.split(capacity_batch, dim=0)
            ]
            return torch.cat([item[0] for item in pieces], dim=0), (
                torch.cat([item[1][0] for item in pieces], dim=1),
                torch.cat([item[1][1] for item in pieces], dim=1),
            )
        if self.role == "temporal" and steps > capacity_steps:
            output, state = chunked_bidirectional(
                value, capacity_steps, self._run_direction
            )
            return output.to(value.dtype), tuple(item.to(value.dtype) for item in state)
        if batch > capacity_batch or steps > capacity_steps:
            raise ValueError(
                f"F210 LSTM shape {(batch, steps)} exceeds compiled {self.role} bucket "
                f"{(capacity_batch, capacity_steps)}; no CPU fallback was selected"
            )
        count_key = (self.role, capacity_batch, capacity_steps)
        self.pool.calls[count_key] = self.pool.calls.get(count_key, 0) + 1
        if self.pool.spec.get("io", "host") == "host":
            data = value.detach().float().cpu().numpy()
            data = np.pad(
                data, ((0, capacity_batch - batch), (0, capacity_steps - steps), (0, 0))
            )
            data = np.ascontiguousarray(data.transpose(1, 0, 2))
            zero_key = (self.role, capacity_batch)
            if zero_key not in self.pool.host_zeros:
                self.pool.host_zeros[zero_key] = np.zeros(
                    (2, capacity_batch, 256), np.float32
                )
            zero = self.pool.host_zeros[zero_key]
            lengths = np.full((capacity_batch,), steps, dtype=np.int32)
            output, hidden, cell = kernel.run_outputs(
                [
                    data,
                    self.host_weight,
                    self.host_recurrent,
                    self.host_bias,
                    zero,
                    zero,
                    lengths,
                ]
            )
            if not all(
                np.isfinite(item).all()
                for item in [output[:batch, :steps], hidden[:, :batch], cell[:, :batch]]
            ):
                raise RuntimeError(f"Non-finite values from F210 {self.role} OM LSTM")
            return torch.from_numpy(output[:batch, :steps].copy()).to(
                value.device, value.dtype
            ), (
                torch.from_numpy(hidden[:, :batch].copy()).to(
                    value.device, value.dtype
                ),
                torch.from_numpy(cell[:, :batch].copy()).to(value.device, value.dtype),
            )
        padded = torch.nn.functional.pad(
            value.to(self.pool.dtype),
            (0, 0, 0, capacity_steps - steps, 0, capacity_batch - batch),
        )
        data = padded.transpose(0, 1).contiguous()
        key = (self.role, str(value.device), capacity_batch, capacity_steps)
        if key not in self.pool.zeros:
            self.pool.zeros[key] = (
                torch.zeros(
                    2, capacity_batch, 256, device=value.device, dtype=self.pool.dtype
                ),
                torch.zeros(
                    2, capacity_batch, 256, device=value.device, dtype=self.pool.dtype
                ),
            )
        zero_h, zero_c = self.pool.zeros[key]
        length_key = (key, steps)
        if length_key not in self.pool.lengths:
            self.pool.lengths[length_key] = torch.full(
                (capacity_batch,), steps, dtype=torch.int32
            ).to(value.device)
        lengths = self.pool.lengths[length_key]
        output, hidden, cell = kernel.run_tensors(
            [data, self.weight, self.recurrent, self.bias, zero_h, zero_c, lengths]
        )
        return output[:batch, :steps].to(value.dtype), (
            hidden[:, :batch].to(value.dtype),
            cell[:, :batch].to(value.dtype),
        )

    def _run_direction(self, value, direction, state):
        """Use the kernel's forward branch; reverse inputs and weights externally."""
        spec = self.pool.spec[self.role]
        capacity_batch, capacity_steps = spec["batch"], spec["steps"]
        batch, steps, _ = value.shape
        data = (
            torch.nn.functional.pad(
                value.to(self.pool.dtype),
                (0, 0, 0, capacity_steps - steps, 0, capacity_batch - batch),
            )
            .transpose(0, 1)
            .contiguous()
        )
        if state is None:
            h0 = torch.zeros(
                2, capacity_batch, 256, device=value.device, dtype=self.pool.dtype
            )
            c0 = torch.zeros_like(h0)
        else:
            h0, c0 = [
                torch.nn.functional.pad(
                    torch.cat(
                        [
                            item.to(self.pool.dtype),
                            torch.zeros_like(item, dtype=self.pool.dtype),
                        ],
                        dim=0,
                    ),
                    (0, 0, 0, capacity_batch - batch),
                ).contiguous()
                for item in state
            ]
        lengths = torch.full((capacity_batch,), steps, dtype=torch.int32).to(
            value.device
        )
        if direction == 1 and not hasattr(self, "reverse_weight"):
            for name in ["weight", "recurrent", "bias"]:
                host = getattr(self, "host_" + name)[::-1].copy()
                self.register_buffer(
                    "reverse_" + name,
                    torch.from_numpy(host).to(value.device, dtype=self.pool.dtype),
                )
        weights = [
            getattr(self, ("reverse_" if direction else "") + name)
            for name in ["weight", "recurrent", "bias"]
        ]
        if self.pool.spec.get("io", "host") == "host":
            feed = [
                item.detach().cpu().numpy()
                for item in [data, *weights, h0, c0, lengths]
            ]
            output, hidden, cell = [
                torch.from_numpy(item).to(value.device)
                for item in self.pool.kernels[self.role].run_outputs(feed)
            ]
        else:
            output, hidden, cell = self.pool.kernels[self.role].run_tensors(
                [data, *weights, h0, c0, lengths]
            )
        return output[:batch, :steps, :256], (hidden[:1, :batch], cell[:1, :batch])


def replace_lstm(model, manifest):
    pool = LstmKernelPool(manifest)
    count = 0
    try:
        for name, module in list(model.named_modules()):
            if isinstance(module, nn.LSTM):
                parent_name, _, child_name = name.rpartition(".")
                if ".band_rnn." in name:
                    role = "temporal"
                elif ".band_comm." in name:
                    role = "band"
                else:
                    raise ValueError(f"Unexpected F210 LSTM: {name}")
                parent = model.get_submodule(parent_name)
                setattr(parent, child_name, OmLSTM(module, pool, role))
                count += 1
        if count != 12:
            raise ValueError(f"Expected 12 original F210 LSTMs, found {count}")
    except Exception:
        pool.close()
        raise
    return pool
