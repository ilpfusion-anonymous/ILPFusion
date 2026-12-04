from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ProfileConfig:
    iterations: int = 30
    warmup: int = 20
    gpu_warmup: int = 10
    cache_policy: str = "hot"
    flush_bytes: int = 0  # 0 selects max(16 MiB, 2 * measured L2 size)
    input_residency: str = "gpu_session_tensor_readers"

    def validate(self):
        for name, minimum in (("iterations", 3), ("warmup", 1), ("gpu_warmup", 1), ("flush_bytes", 0)):
            if type(getattr(self, name)) is not int or getattr(self, name) < minimum:
                raise ValueError("invalid profiling " + name)
        if self.cache_policy not in {"hot", "flush_l2"}:
            raise ValueError("unknown cache policy")
        if self.cache_policy == "hot" and self.flush_bytes:
            raise ValueError("flush_bytes requires flush_l2 policy")
        if self.input_residency != "gpu_session_tensor_readers":
            raise ValueError("timed inputs must remain on the GPU")

    def to_dict(self):
        return asdict(self)
