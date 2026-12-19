"""Shared opt-in Nano switches; importing this module never loads a model."""
import argparse
import os

OPTIONS = {
    "encoder-prepack": "TSASR_NANO_ENCODER_PREPACK",
    "pack-projections": "TSASR_NANO_PACK_PROJECTIONS",
    "joint-rope": "TSASR_NANO_JOINT_ROPE",
    "grouped-attention": "TSASR_NANO_GROUPED_ATTENTION",
    "fused-rms": "TSASR_NANO_FUSED_RMS",
    "beam-indices": "TSASR_NANO_BEAM_INDICES",
    "fsmn-c0": "TSASR_NANO_FSMN_C0",
}


def add_nano_options(parser):
    for option in OPTIONS:
        parser.add_argument("--nano-" + option, action=argparse.BooleanOptionalAction,
                            default=None, help=("validated private FSMN C0 ASR kernel; default off"
                                if option == "fsmn-c0" else "independent caibinghao Nano candidate; default off"))


def apply_nano_options(args):
    for option, variable in OPTIONS.items():
        value = getattr(args, "nano_" + option.replace("-", "_"))
        if value is not None:
            os.environ[variable] = "1" if value else "0"
