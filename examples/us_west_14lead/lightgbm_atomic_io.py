"""Serialize via Python text IO so native LightGBM never opens Unicode paths."""
from pathlib import Path
import json


def save_atomic(model, path, num_iteration=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = model.model_to_string(num_iteration=num_iteration)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def load_text(path):
    import lightgbm as lgb
    return lgb.Booster(model_str=Path(path).read_text(encoding="utf-8"))


class PeriodicTextCheckpoint:
    """Training checkpoint for explicit warm starts, not exact RNG restoration."""
    order = 20
    before_iteration = False

    def __init__(self, path, config_sha256, every=100, initial_best_score=float("inf"), initial_best_iteration=None):
        self.path = Path(path)
        self.config_sha256 = config_sha256
        self.every = every
        self.best_score = initial_best_score
        self.best_iteration = initial_best_iteration

    def __call__(self, env):
        iteration = env.iteration + 1
        score = next(float(row[2]) for row in env.evaluation_result_list if row[0] == "validation_2024")
        if score < self.best_score:
            self.best_score, self.best_iteration = score, iteration
        if iteration == 1 or iteration % self.every == 0:
            save_atomic(env.model, self.path, num_iteration=iteration)
            best_path = self.path.with_name(self.path.stem + "_best.txt")
            save_atomic(env.model, best_path, num_iteration=self.best_iteration)
            meta = dict(iteration=iteration, best_iteration=self.best_iteration,
                        current_validation_mae=score, best_validation_mae=self.best_score,
                        config_sha256=self.config_sha256,
                        recovery_kind="warm_start_model_only_not_exact_training_state")
            p = self.path.with_suffix(".json")
            t = p.with_suffix(".json.tmp")
            t.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            t.replace(p)
