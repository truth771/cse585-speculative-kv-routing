"""Cross-dataset pretraining and transfer predictors (Family D).

Implements three distinct pretraining designs: a hierarchical TraceLab
empirical prior, a SWE-smith pretrained token-embedding neural network, and a
leave-one-dataset-out (LODO) multi-corpus feature MLP.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from analysis.predictors.argument import improved_category_key
from analysis.predictors.base import BasePredictor
from analysis.predictors.neural import DenseFeatureMlp, TextEmbedMlpPredictor
from proxy.predictor import Estimate, Source, TurnContext
from proxy.predictors.base import NUM_LENGTH_BINS, LabeledTurn, bin_index, cdf_tail_prob
from proxy.predictors.features import primary_bash_tokens

_BASH_NAMES = frozenset({"shell", "bash", "Bash", "execute_bash", "exec_command"})


def _valid_wait(wait_s: float | None) -> float | None:
    """Compute the valid wait.

    Args:
        wait_s: Wait s as a number.

    Returns:
        The valid wait, or nothing when it is absent.
    """
    if wait_s is None or not math.isfinite(wait_s) or wait_s < 0:
        return None
    return float(wait_s)


def _hierarchical_keys(turn: TurnContext) -> tuple[str, str, str] | None:
    """Compute the hierarchical keys.

    Args:
        turn: Turn whose categories is read.

    Returns:
        The coarse, the exe, and the fine, or nothing when it is absent.
    """
    cats = [c for c in turn.categories if c is not None]
    if not turn.tool_calls and not cats:
        return None

    fine = improved_category_key(turn) or (cats[0] if cats else "tool")

    if turn.tool_calls:
        call = turn.tool_calls[0]

        raw_name = str(call.get("name") or (cats[0] if cats else "tool"))

        exes = call.get("executables")

        args = call.get("args")

        cmd = args.get("command") if isinstance(args, dict) else None

        if raw_name in _BASH_NAMES:
            coarse = "shell"

            if isinstance(cmd, str) and cmd:
                exe, _, _ = primary_bash_tokens(cmd)

            elif isinstance(exes, (list, tuple)) and exes:
                exe = str(exes[0]).lower()
            else:
                exe = fine.split("|", 1)[0].split(">", 1)[0]
        else:
            coarse = raw_name.lower()

            exe = coarse
    else:
        coarse = str(cats[0]).lower()

        exe = coarse

    return coarse, exe, fine


class PretrainedTraceLabPriorPredictor(BasePredictor):
    """Hierarchical 12-bin prior pretrained on TraceLab and optionally adapted online.

    Initialize TraceLab prior and online adaptation hyperparameters.

    Args:
        prior_strength: Prior strength as a number.
        adapt_strength: Adapt strength as a number.
        online_adapt: Whether online adapt is enabled.
    """

    name = "pretrain_tracelab_prior"
    family = "pretrain"
    supports_args = True

    def __init__(
        self,
        prior_strength: float = 8.0,
        adapt_strength: float = 10.0,
        online_adapt: bool = True,
    ) -> None:
        self.prior_strength = prior_strength
        self.adapt_strength = adapt_strength
        self.online_adapt = online_adapt

        self._prior_global = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        self._prior_coarse: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(NUM_LENGTH_BINS, dtype=np.float64))
        self._prior_exe: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(NUM_LENGTH_BINS, dtype=np.float64))
        self._prior_fine: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(NUM_LENGTH_BINS, dtype=np.float64))

        self._prior_waits_global: list[float] = []
        self._prior_waits_exe: dict[str, list[float]] = defaultdict(list)

        self._target_global = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        self._target_exe: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(NUM_LENGTH_BINS, dtype=np.float64))
        self._target_fine: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(NUM_LENGTH_BINS, dtype=np.float64))
        self._target_waits_global: deque[float] = deque(maxlen=512)

        self._target_waits_exe: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=512))

    def fit_pretrain(self, turns: Sequence[LabeledTurn]) -> None:
        """Fit hierarchical length histograms and bounded wait samples from pretraining turns.

        Args:
            turns: Turns walked one t at a time.
        """
        for t in turns:
            keys = _hierarchical_keys(t.features)
            if keys is None:
                continue
            coarse, exe, fine = keys

            b = bin_index(t.append_tokens)
            self._prior_global[b] += 1.0
            self._prior_coarse[coarse][b] += 1.0
            self._prior_exe[exe][b] += 1.0
            self._prior_fine[fine][b] += 1.0

            valid_wait = _valid_wait(t.wait_s)
            if valid_wait is not None:
                if len(self._prior_waits_global) < 256:
                    self._prior_waits_global.append(valid_wait)
                if len(self._prior_waits_exe[exe]) < 128:
                    self._prior_waits_exe[exe].append(valid_wait)

    def save(self, path: Path) -> None:
        """Persist pretrained TraceLab histograms to a JSON file.

        Args:
            path: Path whose parent is read.
        """
        payload = {
            "prior_strength": self.prior_strength,
            "adapt_strength": self.adapt_strength,
            "global": self._prior_global.tolist(),
            "coarse": {k: v.tolist() for k, v in self._prior_coarse.items()},
            "exe": {k: v.tolist() for k, v in self._prior_exe.items()},
            "fine": {k: v.tolist() for k, v in self._prior_fine.items()},
            "waits_global": self._prior_waits_global,
            "waits_exe": dict(self._prior_waits_exe),
        }

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, *, online_adapt: bool = True) -> PretrainedTraceLabPriorPredictor:
        """Load a serialized TraceLab prior JSON into a fresh predictor.

        Args:
            path: Path whose read text is read.
            online_adapt: Online adapt passed to class.

        Returns:
            The object.
        """
        payload = json.loads(path.read_text(encoding="utf-8"))
        obj = cls(
            prior_strength=float(payload["prior_strength"]),
            adapt_strength=float(payload["adapt_strength"]),
            online_adapt=online_adapt,
        )

        obj._prior_global = np.asarray(payload["global"], dtype=np.float64)
        for k, v in payload["coarse"].items():
            obj._prior_coarse[k] = np.asarray(v, dtype=np.float64)
        for k, v in payload["exe"].items():
            obj._prior_exe[k] = np.asarray(v, dtype=np.float64)
        for k, v in payload["fine"].items():
            obj._prior_fine[k] = np.asarray(v, dtype=np.float64)

        obj._prior_waits_global = list(payload["waits_global"])
        for k, v in payload["waits_exe"].items():
            obj._prior_waits_exe[k] = list(v)
        return obj

    def clone_fresh(self, *, online_adapt: bool | None = None) -> PretrainedTraceLabPriorPredictor:
        """Return a copy with frozen pretraining state and empty target adaptation counts.

        Args:
            online_adapt: Online adapt used by this function.

        Returns:
            The copy object.
        """
        copy_obj = PretrainedTraceLabPriorPredictor(
            prior_strength=self.prior_strength,
            adapt_strength=self.adapt_strength,
            online_adapt=self.online_adapt if online_adapt is None else online_adapt,
        )

        copy_obj._prior_global = self._prior_global.copy()
        for k, v in self._prior_coarse.items():
            copy_obj._prior_coarse[k] = v.copy()
        for k, v in self._prior_exe.items():
            copy_obj._prior_exe[k] = v.copy()
        for k, v in self._prior_fine.items():
            copy_obj._prior_fine[k] = v.copy()

        copy_obj._prior_waits_global = list(self._prior_waits_global)
        for k, v in self._prior_waits_exe.items():
            copy_obj._prior_waits_exe[k] = list(v)
        return copy_obj

    def _prior_probs(self, coarse: str, exe: str, fine: str) -> np.ndarray:
        """Compute the prior probs.

        Args:
            coarse: Coarse text.
            exe: Exe text.
            fine: Fine text.

        Returns:
            The scaled value when the guard holds, otherwise the p e.
        """
        uniform = np.full(NUM_LENGTH_BINS, 1.0 / NUM_LENGTH_BINS, dtype=np.float64)
        n_g = float(self._prior_global.sum())
        p_g = (self._prior_global + uniform) / (n_g + 1.0)

        m = self.prior_strength
        c_cnt = self._prior_coarse.get(coarse)
        p_c = (c_cnt + m * p_g) / (float(c_cnt.sum()) + m) if c_cnt is not None else p_g

        e_cnt = self._prior_exe.get(exe)
        p_e = (e_cnt + m * p_c) / (float(e_cnt.sum()) + m) if e_cnt is not None else p_c

        f_cnt = self._prior_fine.get(fine)
        return (f_cnt + m * p_e) / (float(f_cnt.sum()) + m) if f_cnt is not None else p_e

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Replay target training turns only when online adaptation is enabled.

        Args:
            turns: Turns passed to fit offline.
        """
        if not self.online_adapt:
            return
        super().fit_offline(turns)

    def predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Predict tail probability blending TraceLab hierarchical prior with target history.

        Args:
            turn: Turn passed to hierarchical keys.
            threshold_tokens: Threshold tokens passed to cdf tail prob.

        Returns:
            The Estimate.
        """
        keys = _hierarchical_keys(turn)
        if keys is None or self._prior_global.sum() == 0:
            return Estimate(0.0, (), "default", 0)

        coarse, exe, fine = keys
        prior_p = self._prior_probs(coarse, exe, fine)
        n_tgt_g = float(self._target_global.sum())

        if self.online_adapt and n_tgt_g > 0:
            a = self.adapt_strength
            p_tgt_g = (self._target_global + a * prior_p) / (n_tgt_g + a)
            e_tgt = self._target_exe.get(exe)
            p_tgt_e = (e_tgt + a * p_tgt_g) / (float(e_tgt.sum()) + a) if e_tgt is not None else p_tgt_g
            f_tgt = self._target_fine.get(fine)
            final_probs = (f_tgt + a * p_tgt_e) / (float(f_tgt.sum()) + a) if f_tgt is not None else p_tgt_e

            source: Source = "category" if (f_tgt is not None or e_tgt is not None) else "global"
            hist_n = int(self._prior_global.sum() + n_tgt_g)
        else:
            final_probs = prior_p
            source = "category" if exe in self._prior_exe else "global"
            hist_n = int(self._prior_global.sum())

        exe_waits = self._target_waits_exe.get(exe)
        if exe_waits is not None and len(exe_waits) >= 3:
            waits: Iterable[float] = exe_waits
        else:
            waits = self._target_waits_global or self._prior_waits_exe.get(exe) or self._prior_waits_global
        return Estimate(cdf_tail_prob(final_probs, threshold_tokens), tuple(waits), source, hist_n)

    def update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Adapt target counts online when enabled and record target waits.

        Args:
            turn: Turn passed to hierarchical keys.
            append_tokens: Append tokens passed to bin index.
            wait_s: Wait s passed to valid wait.
        """
        keys = _hierarchical_keys(turn)
        valid_wait = _valid_wait(wait_s)
        if valid_wait is not None:
            self._target_waits_global.append(valid_wait)
            if keys is not None:
                self._target_waits_exe[keys[1]].append(valid_wait)

        if not self.online_adapt or keys is None:
            return
        _, exe, fine = keys
        b = bin_index(append_tokens)
        self._target_global[b] += 1.0
        self._target_exe[exe][b] += 1.0
        self._target_fine[fine][b] += 1.0


class _PretrainedNeuralTransferBase(BasePredictor):
    """Wrap a pretrained neural network with clean checkpointing and online adaptation.

    Args:
        online_adapt: Whether online adapt is enabled.
        online_lr: Online lr as a number.
    """

    family = "pretrain"

    def __init__(self, online_adapt: bool = True, online_lr: float = 1e-3) -> None:
        self.online_adapt = online_adapt
        self.online_lr = online_lr
        self._pretrained_state: dict[str, np.ndarray] | None = None
        self.net: Any = None

    def fit_pretrain(self, turns: Sequence[LabeledTurn]) -> None:
        """Train the underlying neural network on an external pretraining corpus.

        Args:
            turns: Turns passed to fit offline.
        """
        self.net.fit_offline(turns)
        self._pretrained_state = self.net.state_dict()

    def save(self, path: Path) -> None:
        """Save pretrained weights to a compressed ``.npz`` file.

        Args:
            path: Path whose parent is read.
        """
        state = self._pretrained_state or self.net.state_dict()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, allow_pickle=True, **state)

    def load(self, path: Path) -> None:
        """Load pretrained weights from an ``.npz`` file.

        Args:
            path: Path passed to load.
        """
        with np.load(path, allow_pickle=False) as archive:
            state = {key: archive[key] for key in archive.files}
        self._pretrained_state = {k: v.copy() for k, v in state.items()}
        self.net.load_state_dict(state, reset_waits=True)

    def reset_to_pretrained(self, *, online_adapt: bool | None = None) -> None:
        """Restore exact pretrained weights and reset target wait trackers.

        Args:
            online_adapt: Online adapt used by this function.
        """
        adapt = self.online_adapt if online_adapt is None else online_adapt
        self.online_adapt = adapt
        self.net.online_lr = self.online_lr if adapt else 0.0
        if self._pretrained_state is not None:
            self.net.load_state_dict(self._pretrained_state, reset_waits=True)

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Fine-tune on target training turns only when adaptation is enabled.

        Args:
            turns: Turns passed to fit offline.
        """
        if not self.online_adapt:
            return
        self.net.fit_offline(turns)

    def predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Delegate prediction to the pretrained neural network.

        Args:
            turn: Turn passed to predict.
            threshold_tokens: Threshold tokens passed to predict.

        Returns:
            The predict.
        """
        return self.net.predict(turn, threshold_tokens)

    def update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Record waits and optionally perform online fine-tuning.

        Args:
            turn: Turn used by this function.
            append_tokens: Append tokens as a number.
            wait_s: Wait s as a number.
        """
        self.net.online_lr = self.online_lr if self.online_adapt else 0.0
        self.net.update(turn, append_tokens, wait_s)


class PretrainedTextNnPredictor(_PretrainedNeuralTransferBase):
    """Token-embedding MLP pretrained on external SWE-smith bash trajectories.

    Initialize a SWE-smith transferable ``TextEmbedMlpPredictor``.

    Args:
        seed: Seed passed to Text Embed Mlp Predictor.
        epochs: Epochs passed to Text Embed Mlp Predictor.
        online_adapt: Online adapt passed to initial.
        online_lr: Online lr passed to initial.
    """

    name = "pretrain_swesmith_text_nn"
    supports_args = True

    def __init__(self, seed: int = 17, epochs: int = 10, online_adapt: bool = True, online_lr: float = 1e-3) -> None:
        super().__init__(online_adapt=online_adapt, online_lr=online_lr)
        self.seed = seed
        self.epochs = epochs
        self.net = TextEmbedMlpPredictor(
            seed=seed,
            epochs=epochs,
            online_lr=online_lr if online_adapt else 0.0,
        )

    def clone_fresh(self, *, online_adapt: bool | None = None) -> PretrainedTextNnPredictor:
        """Create a fresh instance initialized with the saved pretrained weights.

        Args:
            online_adapt: Online adapt used by this function.

        Returns:
            The clone.
        """
        adapt = self.online_adapt if online_adapt is None else online_adapt

        clone = PretrainedTextNnPredictor(
            seed=self.seed,
            epochs=self.epochs,
            online_adapt=adapt,
            online_lr=self.online_lr,
        )

        if self._pretrained_state is not None:
            clone._pretrained_state = {k: v.copy() for k, v in self._pretrained_state.items()}

            clone.reset_to_pretrained(online_adapt=adapt)

        return clone


class PretrainedMultiCorpusMlpPredictor(_PretrainedNeuralTransferBase):
    """Feature MLP pretrained via leave-one-dataset-out (LODO) multi-corpus transfer.

    Initialize a cross-harness transferable ``DenseFeatureMlp``.

    Args:
        seed: Seed passed to Feature Mlp Predictor.
        epochs: Epochs passed to Feature Mlp Predictor.
        online_adapt: Online adapt passed to initial.
        online_lr: Online lr passed to initial.
    """

    name = "pretrain_lodo_feature_mlp"
    supports_args = True

    def __init__(self, seed: int = 17, epochs: int = 12, online_adapt: bool = True, online_lr: float = 1e-3) -> None:
        super().__init__(online_adapt=online_adapt, online_lr=online_lr)
        self.seed = seed
        self.epochs = epochs
        self.net = DenseFeatureMlp(
            seed=seed,
            epochs=epochs,
            online_lr=online_lr if online_adapt else 0.0,
        )

    def clone_fresh(self, *, online_adapt: bool | None = None) -> PretrainedMultiCorpusMlpPredictor:
        """Create a fresh instance initialized with the saved LODO weights.

        Args:
            online_adapt: Online adapt used by this function.

        Returns:
            The clone.
        """
        adapt = self.online_adapt if online_adapt is None else online_adapt

        clone = PretrainedMultiCorpusMlpPredictor(
            seed=self.seed,
            epochs=self.epochs,
            online_adapt=adapt,
            online_lr=self.online_lr,
        )

        if self._pretrained_state is not None:
            clone._pretrained_state = {k: v.copy() for k, v in self._pretrained_state.items()}

            clone.reset_to_pretrained(online_adapt=adapt)

        return clone
