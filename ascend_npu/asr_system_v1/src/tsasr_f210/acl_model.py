"""Resident Ascend OM execution with reusable device buffers."""

import numpy as np
import os
import time


def check(code, operation):
    if code != 0:
        raise RuntimeError(f"{operation} failed: ACL error {code}")


class OmModel:
    def __init__(self, path, device=0, *, manage_runtime=True):
        import acl

        self.acl = acl
        self.manage_runtime = manage_runtime
        if manage_runtime:
            check(acl.init(), "acl.init")
            check(acl.rt.set_device(device), "set_device")
        self.device = device
        self.model_id, code = acl.mdl.load_from_file(str(path))
        check(code, "load_from_file")
        self.desc = acl.mdl.create_desc()
        check(acl.mdl.get_desc(self.desc, self.model_id), "get_desc")
        self.inputs, self.in_buffers = self._dataset(True)
        self.outputs, self.out_buffers = self._dataset(False)
        self.closed = False
        self.profile = []
        self._output_specs = None

    def _dataset(self, inputs):
        acl = self.acl
        count = (
            acl.mdl.get_num_inputs(self.desc)
            if inputs
            else acl.mdl.get_num_outputs(self.desc)
        )
        dataset, buffers = acl.mdl.create_dataset(), []
        for index in range(count):
            size = (
                acl.mdl.get_input_size_by_index
                if inputs
                else acl.mdl.get_output_size_by_index
            )(self.desc, index)
            ptr, code = acl.rt.malloc(size, 0)
            check(code, "malloc")
            buf = acl.create_data_buffer(ptr, size)
            _, code = acl.mdl.add_dataset_buffer(dataset, buf)
            check(code, "add_dataset_buffer")
            buffers.append((ptr, size, buf))
        return dataset, buffers

    def __call__(self, arrays):
        return self.run_outputs(arrays)[0].reshape(-1)

    def run_outputs(self, arrays):
        """Return each output with its model-declared shape and data type."""
        acl = self.acl
        if len(arrays) != len(self.in_buffers):
            raise ValueError("Wrong number of OM inputs")
        for array, (ptr, size, _) in zip(arrays, self.in_buffers):
            array = np.ascontiguousarray(array)
            if array.nbytes != size:
                raise ValueError(
                    f"OM input size {size} differs from array size {array.nbytes}"
                )
            check(
                acl.rt.memcpy(ptr, size, array.ctypes.data, array.nbytes, 1),
                "H2D memcpy",
            )
        check(acl.mdl.execute(self.model_id, self.inputs, self.outputs), "execute")
        types = {
            0: np.float32,
            1: np.float16,
            2: np.int8,
            3: np.int32,
            4: np.uint8,
            6: np.int16,
            7: np.uint16,
            8: np.uint32,
            9: np.int64,
            10: np.uint64,
            11: np.float64,
            12: np.bool_,
        }
        outputs = []
        for index, (ptr, size, _) in enumerate(self.out_buffers):
            kind = acl.mdl.get_output_data_type(self.desc, index)
            if kind not in types:
                raise ValueError(f"Unsupported OM output data type {kind}")
            dimensions, code = acl.mdl.get_output_dims(self.desc, index)
            check(code, "get_output_dims")
            output = np.empty(dimensions["dims"], dtype=types[kind])
            if output.nbytes != size:
                raise ValueError(
                    "Padded or dynamic OM output requires a separate execution adapter"
                )
            check(acl.rt.memcpy(output.ctypes.data, size, ptr, size, 2), "D2H memcpy")
            outputs.append(output)
        return outputs

    def run_tensors(self, tensors):
        """Execute static OM on the current PyTorch NPU stream, without host copies.

        The caller owns the initialized runtime when manage_runtime=False.
        Dataset descriptors remain alive until stream completion.
        """
        import torch

        acl = self.acl
        if len(tensors) != len(self.in_buffers):
            raise ValueError("Wrong number of OM tensor inputs")
        if any(
            tensor.device.type != "npu" or not tensor.is_contiguous()
            for tensor in tensors
        ):
            raise ValueError("OM tensor inputs must be contiguous NPU tensors")
        kinds = {
            0: torch.float32,
            1: torch.float16,
            3: torch.int32,
            9: torch.int64,
            12: torch.bool,
        }
        started = time.perf_counter()
        if self._output_specs is None:
            specs = []
            for index in range(len(self.out_buffers)):
                dimensions, code = acl.mdl.get_output_dims(self.desc, index)
                check(code, "get_output_dims")
                kind = acl.mdl.get_output_data_type(self.desc, index)
                if kind not in kinds:
                    raise ValueError(f"Unsupported OM tensor output type {kind}")
                specs.append((tuple(dimensions["dims"]), kinds[kind]))
            self._output_specs = specs
        result = [
            torch.empty(shape, device=tensors[0].device, dtype=dtype)
            for shape, dtype in self._output_specs
        ]
        sync_started = execute_started = completed = started
        datasets = []
        try:
            for values, buffers in [
                (tensors, self.in_buffers),
                (result, self.out_buffers),
            ]:
                dataset = acl.mdl.create_dataset()
                descriptors = []
                datasets.append((dataset, descriptors))
                for tensor, (_, size, _) in zip(values, buffers):
                    if tensor.numel() * tensor.element_size() != size:
                        raise ValueError(
                            "OM tensor byte size does not match its static descriptor"
                        )
                    descriptor = acl.create_data_buffer(tensor.data_ptr(), size)
                    descriptors.append(descriptor)
                    _, code = acl.mdl.add_dataset_buffer(dataset, descriptor)
                    check(code, "add_dataset_buffer")
            # PyTorch NPU has a host task queue in addition to the device
            # stream. Flush it before submitting directly through ACL, or an
            # ACL model can read inputs before queued PyTorch copies finish.
            sync_started = time.perf_counter()
            torch.npu.synchronize(tensors[0].device)
            execute_started = time.perf_counter()
            stream = torch.npu.current_stream(tensors[0].device).npu_stream
            check(
                acl.mdl.execute_async(
                    self.model_id, datasets[0][0], datasets[1][0], stream
                ),
                "execute_async",
            )
            check(acl.rt.synchronize_stream(stream), "synchronize_stream")
            completed = time.perf_counter()
        finally:
            for dataset, descriptors in datasets:
                for descriptor in descriptors:
                    check(acl.destroy_data_buffer(descriptor), "destroy_data_buffer")
                check(acl.mdl.destroy_dataset(dataset), "destroy_dataset")
        if os.environ.get("TSASR_TRACE_ACL") == "1":
            self.profile.append(
                dict(
                    descriptor_prepare=sync_started - started,
                    pytorch_queue_sync=execute_started - sync_started,
                    execute_and_stream_sync=completed - execute_started,
                    descriptor_cleanup=time.perf_counter() - completed,
                )
            )
            self.profile[:] = self.profile[-10000:]
        return result

    def close(self):
        if self.closed:
            return
        acl = self.acl
        for dataset, buffers in [
            (self.inputs, self.in_buffers),
            (self.outputs, self.out_buffers),
        ]:
            for ptr, _, buf in buffers:
                check(acl.destroy_data_buffer(buf), "destroy_data_buffer")
                check(acl.rt.free(ptr), "free")
            check(acl.mdl.destroy_dataset(dataset), "destroy_dataset")
        check(acl.mdl.destroy_desc(self.desc), "destroy_desc")
        check(acl.mdl.unload(self.model_id), "unload")
        if self.manage_runtime:
            check(acl.rt.reset_device(self.device), "reset_device")
            check(acl.finalize(), "finalize")
        self.closed = True
