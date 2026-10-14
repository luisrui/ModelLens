# pairwise_data.py
from __future__ import annotations
from dataclasses import dataclass
import os
import re
import pickle
import warnings
from typing import Optional, Sequence, Tuple, Dict, List
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from itertools import cycle
from module.utils.family_extractor import load_or_create_family_mappings
from module.utils.model_profile import load_model_profile, get_model_size_b

def _normalize_model_name(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower())

def _load_json_optional(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return obj if isinstance(obj, dict) else {}
    except FileNotFoundError:
        return {}


def _build_model_alias_map(model2id: Dict[str, int]) -> Dict[str, str]:
    alias_map: Dict[str, str] = {}
    for key in model2id.keys():
        n = _normalize_model_name(key)
        aliases = {n, n.replace("-", ""), re.sub(r"[^a-z0-9]+", "", n)}
        if "/" in n:
            base = n.split("/")[-1]
            aliases.update({base, base.replace("-", ""), re.sub(r"[^a-z0-9]+", "", base)})
        for alias in aliases:
            # keep first-seen mapping to ensure deterministic resolution
            if alias and alias not in alias_map:
                alias_map[alias] = key
    return alias_map


def _canonical_backbone_token(name: str) -> str:
    tok = re.sub(r"[^a-z0-9]+", "", str(name).lower())
    alias = {
        "inception3": "inceptionv3",
        "mnasnet10": "mnasnet10",
        "mnasnet10py": "mnasnet10",
        "mnasnet1_0": "mnasnet10",
    }
    if tok in alias:
        return alias[tok]
    if tok.startswith("resnet") and tok[6:].isdigit():
        return f"resnet{tok[6:]}"
    if tok.startswith("densenet") and tok[8:].isdigit():
        return f"densenet{tok[8:]}"
    return tok


def _resolve_model_key(model_name: str, model2id: Dict[str, int], model_alias_map: Dict[str, str]) -> Optional[str]:
    n = _normalize_model_name(model_name)
    cands = [
        n,
        n.replace("-", ""),
        re.sub(r"[^a-z0-9]+", "", n),
    ]
    if "/" in n:
        base = n.split("/")[-1]
        cands.extend([base, base.replace("-", ""), re.sub(r"[^a-z0-9]+", "", base)])
    for c in cands:
        if c in model2id:
            return c
        m = model_alias_map.get(c)
        if m is not None and m in model2id:
            return m

    # backbone-token fallback for names like "inception v3" / "densenet-121"
    t = _canonical_backbone_token(model_name)
    for key in model2id.keys():
        if _canonical_backbone_token(key) == t:
            return key
    return None


def _normalize_dataset_token(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def _dataset_alias_candidates(name: str) -> List[str]:
    raw = str(name).strip()
    n = _normalize_dataset_token(raw)
    alias_map = {
        "pets": ["Pets", "pet", "Pet", "Oxford-IIIT Pets"],
        "pet": ["Pets", "pet", "Pet", "Oxford-IIIT Pets"],
        "oxfordiiitpets": ["Pets", "pet", "Pet", "Oxford-IIIT Pets"],
        "cars": ["Cars", "cars196", "CARS196"],
        "cars196": ["Cars", "cars196", "CARS196"],
        "flowers102": ["Flowers102", "Flowers-102"],
        "food101": ["Food101", "food101", "Food-101"],
        "renderedsst2": ["RenderedSST2", "Rendered SST2"],
        "stl10": ["STL10", "STL-10"],
        "cifar10": ["CIFAR10", "cifar10", "CIFAR-10"],
        "cifar100": ["CIFAR100", "cifar100", "CIFAR-100"],
        "caltech101": ["Caltech101", "Caltech-101"],
    }
    cands = [raw, raw.lower(), raw.upper()]
    cands.extend(alias_map.get(n, []))
    out = []
    seen = set()
    for c in cands:
        if c and c not in seen:
            out.append(c)
            seen.add(c)
    return out


def _build_exclude_dataset_tokens(names: Sequence[str]) -> set[str]:
    """
    Build a normalized token set for dataset-level exclusion.
    """
    canonical_alias = {
        "aircraft": ["Aircraft"],
        "cars": ["Cars", "CARS196", "cars196"],
        "dtd": ["DTD"],
        "pets": ["Pets", "Pet", "Oxford-IIIT Pets"],
        "pet": ["Pets", "Pet", "Oxford-IIIT Pets"],
        "flowers102": ["Flowers102", "Flowers-102"],
        "food101": ["Food101", "Food-101", "food101"],
        "country211": ["Country211"],
        "eurosat": ["EuroSAT"],
    }
    out: set[str] = set()
    for raw in names:
        key = _normalize_dataset_token(raw)
        if not key:
            continue
        out.add(key)
        for alias in canonical_alias.get(key, []):
            out.add(_normalize_dataset_token(alias))
    return out


def _build_include_dataset_tokens(names: Sequence[str]) -> set[str]:
    # Reuse the same normalization/alias expansion for include filtering.
    return _build_exclude_dataset_tokens(names)


def _filter_origin_data_by_excluded_datasets(
    origin_data: pd.DataFrame,
    exclude_tokens: set[str],
) -> tuple[pd.DataFrame, int]:
    if not exclude_tokens:
        return origin_data, 0
    ds_tokens = origin_data["dataset"].astype(str).map(_normalize_dataset_token)
    removed_mask = ds_tokens.isin(exclude_tokens)
    removed = int(removed_mask.sum())
    if removed <= 0:
        return origin_data, 0
    return origin_data.loc[~removed_mask].copy(), removed


def _filter_origin_data_by_included_datasets(
    origin_data: pd.DataFrame,
    include_tokens: set[str],
) -> tuple[pd.DataFrame, int]:
    if not include_tokens:
        return origin_data, 0
    ds_tokens = origin_data["dataset"].astype(str).map(_normalize_dataset_token)
    keep_mask = ds_tokens.isin(include_tokens)
    removed = int((~keep_mask).sum())
    return origin_data.loc[keep_mask].copy(), removed


def _canonicalize_dataset_name(name: str) -> str:
    token = _normalize_dataset_token(name)
    canonical = {
        "aircraft": "Aircraft",
        "cars": "Cars",
        "cars196": "Cars",
        "dtd": "DTD",
        "pets": "Pets",
        "pet": "Pets",
        "oxfordiiitpets": "Pets",
        "flowers102": "Flowers102",
        "food101": "Food101",
        "country211": "Country211",
        "eurosat": "EuroSAT",
        "sun397": "SUN397",
        "svhn": "SVHN",
        "gtsrb": "GTSRB",
        "renderedsst2": "RenderedSST2",
        "stl10": "STL10",
        "caltech101": "Caltech101",
        "cifar10": "CIFAR10",
        "cifar100": "CIFAR100",
    }
    return canonical.get(token, str(name))


def _build_dataset_token2id(dataset2id: Dict[str, int]) -> Dict[str, int]:
    token2id: Dict[str, int] = {}
    for name, dsid in dataset2id.items():
        tok = _normalize_dataset_token(name)
        if tok and tok not in token2id:
            token2id[tok] = dsid
    return token2id


def _resolve_dataset_id(dataset2id: Dict[str, int], token2id: Dict[str, int], dataset_name: str) -> Optional[int]:
    if dataset_name in dataset2id:
        return dataset2id[dataset_name]
    return token2id.get(_normalize_dataset_token(dataset_name))


def _extract_pure_metric(composite_key: str) -> str:
    """Extract the actual metric name from a composite 'task::metric' key.

    The metric column in train_data.csv stores composite keys like
    ``visual_question_answering::accuracy``.  The ``task::`` prefix is only
    used for *grouping* during ranklist construction – the real metric
    dimension is the part after ``::`` (e.g. ``accuracy``).
    """
    parts = str(composite_key).split("::", 1)
    return parts[1] if len(parts) == 2 else parts[0]


def _build_pure_metric2id(raw_metric_names) -> Dict[str, int]:
    """Build a metric2id mapping that uses **pure** metric names only.

    Accepts an iterable of composite keys (``task::metric``) or plain metric
    names and returns ``{pure_metric: int_id}`` with deterministic ordering.
    """
    pure_names: set = set()
    for name in raw_metric_names:
        pure_names.add(_extract_pure_metric(name))
    return {m: i for i, m in enumerate(sorted(pure_names))}


def _build_metric_token2id(metric2id: Dict[str, int]) -> Dict[str, int]:
    token2id: Dict[str, int] = {}
    for name, mid in metric2id.items():
        tok = _normalize_dataset_token(name)
        if tok and tok not in token2id:
            token2id[tok] = mid
    return token2id


def _resolve_metric_id(metric2id: Dict[str, int], token2id: Dict[str, int], metric_name: str) -> Optional[int]:
    """Resolve a metric name to its integer ID.

    ``metric_name`` may be a composite key (``task::metric``) or a pure metric
    name.  We always look up the **pure** part so that the embedding space is
    shared across tasks for the same metric.
    """
    pure = _extract_pure_metric(metric_name)
    if pure in metric2id:
        return metric2id[pure]
    # fallback: try the original name directly (handles plain names)
    if metric_name in metric2id:
        return metric2id[metric_name]
    return token2id.get(_normalize_dataset_token(pure))


def _resolve_mode_file(mode_dir: str, candidates: List[str]) -> str:
    """
    Resolve split file path with backward-compatible fallbacks.
    """
    for name in candidates:
        p = os.path.join(mode_dir, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"None of candidate files found under {mode_dir}: {candidates}"
    )


def _load_ms_repr_file(path: str) -> Optional[np.ndarray]:
    payload = _load_ms_payload(path)
    if payload is None:
        return None
    arr = payload.get("ms_hidden", None)
    if arr is None:
        return None
    return np.asarray(arr, dtype=np.float32)


def _load_ms_payload(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (TypeError, pickle.UnpicklingError):
        # Backward compatibility with older PyTorch versions.
        # Some cached payloads contain numpy objects not allowed by weights_only=True.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="You are using `torch.load` with `weights_only=False`",
                category=FutureWarning,
            )
            payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload if isinstance(payload, dict) else None


def _mode_enabled(ms_repr_only_modes, mode: str) -> bool:
    if ms_repr_only_modes is None:
        return mode in {"train", "val"}
    if isinstance(ms_repr_only_modes, str):
        modes = {x.strip() for x in ms_repr_only_modes.split(",") if x.strip()}
        return mode in modes
    if isinstance(ms_repr_only_modes, (list, tuple, set)):
        return mode in set(ms_repr_only_modes)
    return mode in {"train", "val"}

def _setup_dataset_id_vecs(dataset2id, data_dir, mode):
    """
    Build 1-dim vectors containing global (train-canonical) dataset IDs.
    Used by ModelLens when ``use_dataset_id_as_desp: True`` is set in the
    config.  The caller packs these IDs together with the split's real
    description vectors so unseen datasets retain their semantic features.

    The unknown ID deliberately matches ``ModelLens.unk_dataset_id``.  The
    two reserved slots preserve the embedding sizes and the ID-dropout row
    used by existing checkpoints.

    Returns (id_vecs, num_global_datasets, unknown_dataset_id), where
    id_vecs has shape [max_local_id+1, 1].
    """
    train_ds2id_path = os.path.join(data_dir, "train", "train_datasets.json")
    if os.path.exists(train_ds2id_path) and mode != "train":
        with open(train_ds2id_path, "r", encoding="utf-8") as f:
            train_dataset2id = json.load(f)
    else:
        train_dataset2id = dataset2id

    global_unknown_ds_id = (max(train_dataset2id.values()) + 1) if train_dataset2id else 0
    num_global_datasets = global_unknown_ds_id + 1
    unknown_dataset_id = num_global_datasets + 1

    # Build a normalised-token lookup for fuzzy matching
    train_token2id: Dict[str, int] = {}
    for name, gid in train_dataset2id.items():
        tok = _normalize_dataset_token(name)
        if tok and tok not in train_token2id:
            train_token2id[tok] = gid

    max_local_id = max(dataset2id.values()) if dataset2id else 0
    id_vecs = np.full((max_local_id + 1, 1), float(unknown_dataset_id), dtype=np.float32)

    for name, local_id in dataset2id.items():
        gid = train_dataset2id.get(name)
        if gid is None:
            gid = train_token2id.get(_normalize_dataset_token(name))
        if gid is None:
            gid = unknown_dataset_id
        id_vecs[local_id, 0] = float(gid)

    return id_vecs, num_global_datasets, unknown_dataset_id


def _pack_dataset_input(dataset_vecs, dataset_desc_vecs, dataset_id):
    """Return ``[global_dataset_id || description]`` for ModelLens."""
    dataset_input = np.asarray(dataset_vecs[dataset_id], dtype=np.float32)
    if dataset_desc_vecs is None:
        return dataset_input
    dataset_desc = np.asarray(dataset_desc_vecs[dataset_id], dtype=np.float32)
    return np.concatenate((dataset_input, dataset_desc), axis=0)


class EnsembleLoader:
    def __init__(self, list_train_loader, pair_train_loader):
        self.list_train_loader = list_train_loader
        self.pair_train_loader = pair_train_loader

    def __iter__(self):
        if len(self.pair_train_loader) == 0:
            raise ValueError(
                "pair_train_loader is empty. "
                "Likely caused by drop_last=True with small pairwise dataset."
            )
        pair_iter = cycle(self.pair_train_loader)
        for batch_list in self.list_train_loader:
            batch_pair = next(pair_iter)
            yield {
                "list": batch_list,
                "pair": batch_pair,
            }

    def __len__(self):
        return len(self.list_train_loader)

class PairwiseDataset:
    def __init__(self, args, mode: str = "train"):
        self.seed = args.seed

        data_name = args.data_name
        data_dir = f"./data/{data_name}"

        self.model2id = json.load(open(os.path.join(data_dir, "model2id.json")))
        # model2size.json is optional; canonical source is data/unified/model_profile.json
        self.model2size = _load_json_optional(os.path.join(data_dir, "model2size.json"))
        self.task2id = json.load(open(os.path.join(data_dir, "task2id.json")))
        self.model_alias_map = _build_model_alias_map(self.model2id)
        self.use_ms_spider_repr = getattr(args, "use_ms_spider_repr", False)
        self.ms_repr_dir = getattr(args, "ms_repr_dir", None)
        self.ms_repr_only = bool(getattr(args, "ms_repr_only", False)) and _mode_enabled(
            getattr(args, "ms_repr_only_modes", None), mode
        )
        self.exclude_datasets = list(getattr(args, "exclude_datasets", []))
        self.exclude_tokens = _build_exclude_dataset_tokens(self.exclude_datasets)
        self.exclude_enabled = _mode_enabled(getattr(args, "exclude_datasets_modes", None), mode)
        self.include_datasets = list(getattr(args, "include_datasets", []))
        self.include_tokens = _build_include_dataset_tokens(self.include_datasets)
        self.include_enabled = _mode_enabled(getattr(args, "include_datasets_modes", None), mode)
        self.canonicalize_dataset_alias = bool(getattr(args, "canonicalize_dataset_alias", False))

        # Canonical source for family/size is the unified model_profile.
        # Always try to overwrite model2size with profile-provided sizes first.
        try:
            self._model_profile = load_model_profile()
        except Exception:
            self._model_profile = {}
        if self._model_profile:
            for name in self.model2id.keys():
                size_b = get_model_size_b(name, self._model_profile)
                if not np.isnan(size_b):
                    self.model2size[name] = float(size_b)

        mode_dir = os.path.join(data_dir, mode)
        datasets_json_path = _resolve_mode_file(
            mode_dir,
            [f"{mode}_datasets.json", "new_datasets.json", "holdout_datasets.json"],
        )
        vecs_npz_path = _resolve_mode_file(
            mode_dir,
            [f"{mode}_vecs.npz", "new_dataset_vecs.npz", "holdout_vecs.npz"],
        )
        data_csv_path = _resolve_mode_file(
            mode_dir,
            [f"{mode}_data.csv", "holdout_data.csv", "new_dataset_data.csv"],
        )
        self.dataset2id = json.load(open(datasets_json_path))
        self.dataset_token2id = _build_dataset_token2id(self.dataset2id)
        self.id2dataset = {v: k for k, v in self.dataset2id.items()}
        self.id2model = {v: k for k, v in self.model2id.items()}
        self.use_dataset_id_as_desp = bool(getattr(args, "use_dataset_id_as_desp", False))
        if self.use_dataset_id_as_desp:
            (
                self.dataset_vecs,
                self.num_global_datasets,
                self.unknown_dataset_id,
            ) = _setup_dataset_id_vecs(
                self.dataset2id, data_dir, mode,
            )
            self.dataset_desc_vecs = np.load(vecs_npz_path)["vecs"]
        else:
            self.dataset_vecs = np.load(vecs_npz_path)["vecs"]
            self.dataset_desc_vecs = None
            self.num_global_datasets = 0
            self.unknown_dataset_id = 0
        metric2id_path_global = os.path.join(data_dir, "metric2id.json")
        metric2id_path_split = os.path.join(mode_dir, f"{mode}_metric2id.json")
        raw_metric2id: Dict[str, int] = {}
        if os.path.exists(metric2id_path_global):
            raw_metric2id = json.load(open(metric2id_path_global))
        elif os.path.exists(metric2id_path_split):
            raw_metric2id = json.load(open(metric2id_path_split))
        # Normalize composite keys (task::metric) to pure metric names
        self.metric2id = _build_pure_metric2id(raw_metric2id.keys()) if raw_metric2id else {}
        self.metric_token2id = _build_metric_token2id(self.metric2id)
        self.id2metric = {v: k for k, v in self.metric2id.items()}
        # Only load columns we actually use to avoid dtype warnings (e.g., mixed-type model_size).
        self.origin_data = pd.read_csv(
            data_csv_path,
            usecols=lambda c: c in {"task", "dataset", "metric", "model", "value"},
            low_memory=False,
        )
        if "metric" not in self.origin_data.columns:
            self.origin_data["metric"] = "unknown_metric"
        self.origin_data["metric"] = self.origin_data["metric"].astype(str)
        if not self.metric2id:
            raw_metrics = self.origin_data["metric"].astype(str).dropna().unique().tolist()
            self.metric2id = _build_pure_metric2id(raw_metrics)
            self.metric_token2id = _build_metric_token2id(self.metric2id)
            self.id2metric = {v: k for k, v in self.metric2id.items()}
        self.origin_data["model"] = self.origin_data["model"].str.lower()
        cfg_use_dataset_metric_key = bool(getattr(args, "treat_dataset_metric_as_dataset", True))
        has_metric_level_dataset_key = any("||" in str(k) for k in self.dataset2id.keys())
        self.use_dataset_metric_key = cfg_use_dataset_metric_key and has_metric_level_dataset_key
        if self.exclude_tokens and self.exclude_enabled:
            before = len(self.origin_data)
            self.origin_data, removed = _filter_origin_data_by_excluded_datasets(
                self.origin_data, self.exclude_tokens
            )
            if removed > 0:
                print(
                    f"[PairwiseDataset:{mode}] exclude_datasets enabled: "
                    f"filtered rows {before} -> {len(self.origin_data)}, removed={removed}"
                )
        if self.include_tokens and self.include_enabled:
            before = len(self.origin_data)
            self.origin_data, removed = _filter_origin_data_by_included_datasets(
                self.origin_data, self.include_tokens
            )
            if removed > 0:
                print(
                    f"[PairwiseDataset:{mode}] include_datasets enabled: "
                    f"filtered rows {before} -> {len(self.origin_data)}, removed={removed}"
                )
            if self.canonicalize_dataset_alias:
                self.origin_data["dataset"] = self.origin_data["dataset"].map(_canonicalize_dataset_name)

        self.ms_repr_by_dsid = {}
        self.ms_scores_by_dsid = {}
        self.ms_model_list_by_dsid = {}
        self.ms_interaction_by_dsid = {}
        self.ms_repr_found_dsid = set()
        self.ms_repr_dim = 0
        if self.use_ms_spider_repr:
            if not self.ms_repr_dir or (not os.path.isdir(self.ms_repr_dir)):
                raise ValueError(
                    f"use_ms_spider_repr=True but ms_repr_dir is invalid: {self.ms_repr_dir}"
                )
            missing = 0
            for ds_name, ds_id in self.dataset2id.items():
                ms_arr = None
                ms_scores = None
                ms_models = None
                for cand in _dataset_alias_candidates(ds_name):
                    p = os.path.join(self.ms_repr_dir, f"{cand}.pt")
                    payload = _load_ms_payload(p)
                    if payload is None:
                        continue
                    arr = payload.get("ms_hidden", None)
                    if arr is not None:
                        ms_arr = np.asarray(arr, dtype=np.float32)
                    sc = payload.get("ms_scores", None)
                    if sc is not None:
                        ms_scores = np.asarray(sc, dtype=np.float32)
                    ml = payload.get("model_list", None)
                    if ml is not None:
                        ms_models = list(ml)
                    if ms_arr is not None:
                        self.ms_repr_found_dsid.add(ds_id)
                        break
                if ms_arr is None:
                    missing += 1
                    if self.ms_repr_only:
                        continue
                    ms_arr = np.zeros((10, self.ms_repr_dim if self.ms_repr_dim > 0 else 1024), dtype=np.float32)
                if self.ms_repr_dim == 0:
                    self.ms_repr_dim = int(ms_arr.shape[-1])
                self.ms_repr_by_dsid[ds_id] = torch.tensor(ms_arr, dtype=torch.float32)
                if ms_scores is not None:
                    self.ms_scores_by_dsid[ds_id] = torch.tensor(ms_scores, dtype=torch.float32)
                if ms_models is not None:
                    self.ms_model_list_by_dsid[ds_id] = ms_models
                    inter_map = {}
                    for i_m, m_name in enumerate(ms_models):
                        if i_m >= ms_arr.shape[0]:
                            break
                        m_key = _resolve_model_key(m_name, self.model2id, self.model_alias_map)
                        if m_key is None:
                            continue
                        mid = self.model2id[m_key]
                        inter_map[mid] = torch.tensor(ms_arr[i_m], dtype=torch.float32)
                    self.ms_interaction_by_dsid[ds_id] = inter_map
            if self.ms_repr_only:
                keep_names = {
                    name for name, dsid in self.dataset2id.items() if dsid in self.ms_repr_found_dsid
                }
                if self.canonicalize_dataset_alias:
                    keep_names = {_canonicalize_dataset_name(name) for name in keep_names}
                if self.exclude_tokens and self.exclude_enabled:
                    keep_names = {
                        name for name in keep_names
                        if _normalize_dataset_token(name) not in self.exclude_tokens
                    }
                if self.include_tokens and self.include_enabled:
                    keep_names = {
                        name for name in keep_names
                        if _normalize_dataset_token(name) in self.include_tokens
                    }
                before = len(self.origin_data)
                self.origin_data = self.origin_data[self.origin_data["dataset"].isin(keep_names)].copy()
                after = len(self.origin_data)
                print(
                    f"[PairwiseDataset:{mode}] ms_repr_only enabled: "
                    f"filtered rows {before} -> {after}, keep_datasets={len(keep_names)}"
                )
            print(
                f"[PairwiseDataset:{mode}] loaded ms_repr for {len(self.ms_repr_by_dsid)} datasets "
                f"(missing={missing}, dim={self.ms_repr_dim}) from {self.ms_repr_dir}"
            )

        self.ranklists, self.ds_stats = self._build_ranklists_and_stats()

        self.anchors = [] # Find the positive samples for each dataset
        for pseudo_ds_id, arr in self.ranklists.items():
            m = len(arr)
            for pos_idx in range(0, m - 1):
                self.anchors.append((pseudo_ds_id, pos_idx))

        self.alpha = args.alpha
        # In the dataset, "use_size_prior" actually gates whether size buckets
        # are emitted at all. The backbone may still want size_id even when the
        # additive prior is off (use_size_prior=False), so OR in use_size_feature.
        self.use_size_prior = bool(args.use_size_prior) or bool(getattr(args, "use_size_feature", True))
        if self.use_size_prior:
            self.size_edges = np.array(getattr(args, "size_bucket", []), dtype=float)
            self.use_unknown_bucket = True
            self.num_size_buckets = len(self.size_edges) + 1 + (1 if self.use_unknown_bucket else 0)
            self.unknown_bucket_id = len(self.size_edges) + 1

            self.modelid2bucket = {}
            for name, mid in self.model2id.items():
                size = self.model2size.get(name, np.nan)
                bid = self._assign_size_bucket(size)
                self.modelid2bucket[mid] = bid

        # Family prior support
        self.use_family_prior = getattr(args, "use_family_prior", False)
        if self.use_family_prior:
            self.model2family, self.family2id = load_or_create_family_mappings(data_dir, self.model2id)
            self.num_families = len(self.family2id)
            self.unknown_family_id = self.family2id.get("unknown", self.num_families - 1)

            # Build model_id -> family_id mapping
            self.modelid2family = {}
            for name, mid in self.model2id.items():
                fam = self.model2family.get(name, "unknown")
                fid = self.family2id.get(fam, self.unknown_family_id)
                self.modelid2family[mid] = fid

        self._rng_single = np.random.default_rng(self.seed)
        self._rng_workers = {}

    def __len__(self) -> int:
        return len(self.anchors)

    def __getitem__(self, idx: int):
        pseudo_ds_id, pos_model_idx = self.anchors[idx]
        arr = self.ranklists[pseudo_ds_id]
        m = len(arr)

        rng = self._rng()
        neg_idx = rng.integers(low=pos_model_idx + 1, high=m)

        t_id, pos_mid, pos_name, pos_z, pos_metric_id = arr[pos_model_idx]
        _, neg_mid, neg_name, neg_z, neg_metric_id = arr[neg_idx]

        _, ds_id = pseudo_ds_id

        pos_bucket = self.modelid2bucket.get(pos_mid) if self.use_size_prior else None
        neg_bucket = self.modelid2bucket.get(neg_mid) if self.use_size_prior else None

        # Family IDs
        pos_family = self.modelid2family.get(pos_mid) if self.use_family_prior else None
        neg_family = self.modelid2family.get(neg_mid) if self.use_family_prior else None

        # dy = max(0.0, pos_z - neg_z)
        # weight = 1.0 / (1.0 + np.exp(-self.alpha * dy))
        weight = 1.0 # Test trail: uniform weight
        dataset_emb = _pack_dataset_input(
            self.dataset_vecs, self.dataset_desc_vecs, ds_id,
        )
        ms_repr = self.ms_repr_by_dsid.get(ds_id) if self.use_ms_spider_repr else None
        if self.use_ms_spider_repr:
            inter_map = self.ms_interaction_by_dsid.get(ds_id, {})
            zero_vec = torch.zeros(self.ms_repr_dim, dtype=torch.float32)
            pos_ms_interaction = inter_map.get(pos_mid, zero_vec)
            neg_ms_interaction = inter_map.get(neg_mid, zero_vec)
        else:
            pos_ms_interaction = None
            neg_ms_interaction = None

        return (
            torch.tensor(t_id, dtype=torch.long),
            torch.tensor(dataset_emb, dtype=torch.float),
            ms_repr,
            pos_ms_interaction,
            neg_ms_interaction,
            torch.tensor(pos_metric_id, dtype=torch.long),
            torch.tensor(pos_mid, dtype=torch.long),
            pos_name,
            torch.tensor(pos_bucket, dtype=torch.long) if self.use_size_prior else None,
            torch.tensor(pos_family, dtype=torch.long) if self.use_family_prior else None,
            torch.tensor(pos_z, dtype=torch.float),
            torch.tensor(neg_metric_id, dtype=torch.long),
            torch.tensor(neg_mid, dtype=torch.long),
            neg_name,
            torch.tensor(neg_bucket, dtype=torch.long) if self.use_size_prior else None,
            torch.tensor(neg_family, dtype=torch.long) if self.use_family_prior else None,
            torch.tensor(neg_z, dtype=torch.float),
            torch.tensor(weight, dtype=torch.float),
        )

    def _rng(self):
        info = torch.utils.data.get_worker_info()
        if info is None:
            return self._rng_single
        wid = info.id
        if wid not in self._rng_workers:
            self._rng_workers[wid] = np.random.default_rng(self.seed + 10000 + wid)
        return self._rng_workers[wid]

    def _assign_size_bucket(self, size_val) -> int:
        """Map size to bucket id. Intervals: (-inf, e0), [e0,e1), ..., [eK-1, +inf)"""
        try:
            x = float(size_val)
        except (TypeError, ValueError):
            return self.unknown_bucket_id
        if np.isnan(x) or x == 0.0:
            return self.unknown_bucket_id
        bid = int(np.searchsorted(self.size_edges, x, side="right"))
        return bid

    def get_num_models(self) -> int:
        return len(self.model2id)

    def get_num_global_datasets(self) -> int:
        if hasattr(self, "num_global_datasets") and self.num_global_datasets > 0:
            return self.num_global_datasets
        return (max(self.dataset2id.values()) + 1) if self.dataset2id else 0

    def get_unknown_dataset_id(self) -> int:
        return int(getattr(self, "unknown_dataset_id", 0))

    def get_num_size_buckets(self) -> int:
        return self.num_size_buckets

    def get_num_families(self) -> int:
        return self.num_families if self.use_family_prior else 0

    def get_num_tasks(self) -> int:
        return len(self.task2id)

    def get_num_metrics(self) -> int:
        return len(self.metric2id)

    def _build_ranklists_and_stats(self):
        ranklists = {}
        ds_stats = {}
        if self.use_dataset_metric_key and ("metric" in self.origin_data.columns):
            grouped = self.origin_data.groupby(["task", "dataset", "metric"], sort=False)
        else:
            grouped = self.origin_data.groupby(["task", "dataset"], sort=False)

        for key, g in grouped:
            if len(key) == 3:
                task, dataset, group_metric = key
                ds_lookup_name = f"{dataset}||{group_metric}"
            else:
                task, dataset = key
                group_metric = "unknown_metric"
                ds_lookup_name = str(dataset)
            # assign direction: higher is better for now
            t_id = self.task2id[task]
            ds_id = _resolve_dataset_id(self.dataset2id, self.dataset_token2id, ds_lookup_name)
            if ds_id is None:
                continue
            vals = g["value"].astype(float).values
            vals_sorted_idx = np.argsort(vals)[::-1]  # descending
            vals_sorted = vals[vals_sorted_idx]

            # z-score normalization (within this (task,dataset))
            mean = float(vals_sorted.mean())
            std = float(vals_sorted.std()) if vals_sorted.std() > 1e-8 else 1.0
            z_vals = (vals_sorted - mean) / std

            ds_stats[(t_id, ds_id)] = (mean, std)

            arr = []
            for rank_i, idx2 in enumerate(vals_sorted_idx):
                row = g.iloc[idx2]
                mname = row["model"]
                metric_name = str(row.get("metric", group_metric))
                model_key = self.model_alias_map.get(_normalize_model_name(mname))
                if model_key is None:
                    model_key = self.model_alias_map.get(
                        re.sub(r"[^a-z0-9]+", "", _normalize_model_name(mname))
                    )
                mid = self.model2id.get(model_key) if model_key else None
                if mid is None:
                    continue
                metric_id = _resolve_metric_id(self.metric2id, self.metric_token2id, metric_name)
                if metric_id is None:
                    metric_id = self.metric2id.get("unknown_metric", 0)
                z = float(z_vals[rank_i])
                arr.append((t_id, mid, model_key, z, int(metric_id)))
            ranklists[(t_id, ds_id)] = arr

        return ranklists, ds_stats

def pairwise_collate_fn(batch):
    """
    Custom collate function for PairwiseDataset that handles None values.

    Each item in batch is a tuple:
      (t_id, dataset_emb, ms_repr, pos_ms_interaction, neg_ms_interaction,
       pos_metric_id, pos_mid, pos_name, pos_bucket, pos_family, pos_z,
       neg_metric_id, neg_mid, neg_name, neg_bucket, neg_family, neg_z, weight)
    """
    t_ids = torch.stack([item[0] for item in batch])
    dataset_embs = torch.stack([item[1] for item in batch])
    if batch[0][2] is not None:
        ms_repr = torch.stack([item[2] for item in batch])
    else:
        ms_repr = None
    if batch[0][3] is not None:
        pos_ms_interaction = torch.stack([item[3] for item in batch])
        neg_ms_interaction = torch.stack([item[4] for item in batch])
    else:
        pos_ms_interaction = None
        neg_ms_interaction = None
    pos_metric_ids = torch.stack([item[5] for item in batch])
    pos_mids = torch.stack([item[6] for item in batch])
    pos_names = [item[7] for item in batch]

    # Handle pos_bucket (can be None)
    if batch[0][8] is not None:
        pos_buckets = torch.stack([item[8] for item in batch])
    else:
        pos_buckets = None

    # Handle pos_family (can be None)
    if batch[0][9] is not None:
        pos_families = torch.stack([item[9] for item in batch])
    else:
        pos_families = None

    pos_zs = torch.stack([item[10] for item in batch])
    neg_metric_ids = torch.stack([item[11] for item in batch])
    neg_mids = torch.stack([item[12] for item in batch])
    neg_names = [item[13] for item in batch]

    # Handle neg_bucket (can be None)
    if batch[0][14] is not None:
        neg_buckets = torch.stack([item[14] for item in batch])
    else:
        neg_buckets = None

    # Handle neg_family (can be None)
    if batch[0][15] is not None:
        neg_families = torch.stack([item[15] for item in batch])
    else:
        neg_families = None

    neg_zs = torch.stack([item[16] for item in batch])
    weights = torch.stack([item[17] for item in batch])

    return (
        t_ids, dataset_embs, ms_repr, pos_ms_interaction, neg_ms_interaction,
        pos_metric_ids, pos_mids, pos_names, pos_buckets, pos_families, pos_zs,
        neg_metric_ids, neg_mids, neg_names, neg_buckets, neg_families, neg_zs, weights
    )


def make_pairwise_dataloader(
    dataset: PairwiseDataset,
    batch_size: int = 1024,
    shuffle: bool = True,
    sampler=None,
    drop_last: bool = True,
    num_workers: int = 8,
    pin_memory: bool = True,
    persistent_workers: Optional[bool] = None,
) -> DataLoader:
    """
        Return standard PyTorch DataLoader with custom collate_fn to handle None values.
    """
    if persistent_workers is None:
        # set to True for multi-process for better efficiency; must be False for single-process
        persistent_workers = num_workers > 0

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(shuffle and sampler is None),
        sampler=sampler,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        collate_fn=pairwise_collate_fn,
    )

class ListwiseDataset:
    def __init__(self, args, mode: str = "train"):
        data_name = args.data_name
        data_dir = f"./data/{data_name}"

        self.model2id = json.load(open(os.path.join(data_dir, "model2id.json")))
        # model2size.json is optional; canonical source is data/unified/model_profile.json
        self.model2size = _load_json_optional(os.path.join(data_dir, "model2size.json"))
        self.task2id = json.load(open(os.path.join(data_dir, "task2id.json")))
        self.model_alias_map = _build_model_alias_map(self.model2id)
        self.use_ms_spider_repr = getattr(args, "use_ms_spider_repr", False)
        self.ms_repr_dir = getattr(args, "ms_repr_dir", None)
        self.ms_repr_only = bool(getattr(args, "ms_repr_only", False)) and _mode_enabled(
            getattr(args, "ms_repr_only_modes", None), mode
        )
        self.exclude_datasets = list(getattr(args, "exclude_datasets", []))
        self.exclude_tokens = _build_exclude_dataset_tokens(self.exclude_datasets)
        self.exclude_enabled = _mode_enabled(getattr(args, "exclude_datasets_modes", None), mode)
        self.include_datasets = list(getattr(args, "include_datasets", []))
        self.include_tokens = _build_include_dataset_tokens(self.include_datasets)
        self.include_enabled = _mode_enabled(getattr(args, "include_datasets_modes", None), mode)
        self.canonicalize_dataset_alias = bool(getattr(args, "canonicalize_dataset_alias", False))

        # Canonical source for family/size is the unified model_profile.
        try:
            self._model_profile = load_model_profile()
        except Exception:
            self._model_profile = {}
        if self._model_profile:
            for name in self.model2id.keys():
                size_b = get_model_size_b(name, self._model_profile)
                if not np.isnan(size_b):
                    self.model2size[name] = float(size_b)

        mode_dir = os.path.join(data_dir, mode)
        datasets_json_path = _resolve_mode_file(
            mode_dir,
            [f"{mode}_datasets.json", "new_datasets.json", "holdout_datasets.json"],
        )
        vecs_npz_path = _resolve_mode_file(
            mode_dir,
            [f"{mode}_vecs.npz", "new_dataset_vecs.npz", "holdout_vecs.npz"],
        )
        data_csv_path = _resolve_mode_file(
            mode_dir,
            [f"{mode}_data.csv", "holdout_data.csv", "new_dataset_data.csv"],
        )
        self.dataset2id = json.load(open(datasets_json_path))
        self.dataset_token2id = _build_dataset_token2id(self.dataset2id)
        self.id2dataset = {v: k for k, v in self.dataset2id.items()}
        self.id2model = {v: k for k, v in self.model2id.items()}
        self.use_dataset_id_as_desp = bool(getattr(args, "use_dataset_id_as_desp", False))
        if self.use_dataset_id_as_desp:
            (
                self.dataset_vecs,
                self.num_global_datasets,
                self.unknown_dataset_id,
            ) = _setup_dataset_id_vecs(
                self.dataset2id, data_dir, mode,
            )
            self.dataset_desc_vecs = np.load(vecs_npz_path)["vecs"]
        else:
            self.dataset_vecs = np.load(vecs_npz_path)["vecs"]
            self.dataset_desc_vecs = None
            self.num_global_datasets = 0
            self.unknown_dataset_id = 0
        metric2id_path_global = os.path.join(data_dir, "metric2id.json")
        metric2id_path_split = os.path.join(mode_dir, f"{mode}_metric2id.json")
        raw_metric2id: Dict[str, int] = {}
        if os.path.exists(metric2id_path_global):
            raw_metric2id = json.load(open(metric2id_path_global))
        elif os.path.exists(metric2id_path_split):
            raw_metric2id = json.load(open(metric2id_path_split))
        # Normalize composite keys (task::metric) to pure metric names
        self.metric2id = _build_pure_metric2id(raw_metric2id.keys()) if raw_metric2id else {}
        self.metric_token2id = _build_metric_token2id(self.metric2id)
        self.id2metric = {v: k for k, v in self.metric2id.items()}
        # Only load columns we actually use to avoid dtype warnings (e.g., mixed-type model_size).
        self.origin_data = pd.read_csv(
            data_csv_path,
            usecols=lambda c: c in {"task", "dataset", "metric", "model", "value"},
            low_memory=False,
        )
        if "metric" not in self.origin_data.columns:
            self.origin_data["metric"] = "unknown_metric"
        self.origin_data["metric"] = self.origin_data["metric"].astype(str)
        if not self.metric2id:
            raw_metrics = self.origin_data["metric"].astype(str).dropna().unique().tolist()
            self.metric2id = _build_pure_metric2id(raw_metrics)
            self.metric_token2id = _build_metric_token2id(self.metric2id)
            self.id2metric = {v: k for k, v in self.metric2id.items()}
        self.origin_data["model"] = self.origin_data["model"].str.lower()
        cfg_use_dataset_metric_key = bool(getattr(args, "treat_dataset_metric_as_dataset", True))
        has_metric_level_dataset_key = any("||" in str(k) for k in self.dataset2id.keys())
        self.use_dataset_metric_key = cfg_use_dataset_metric_key and has_metric_level_dataset_key
        if self.exclude_tokens and self.exclude_enabled:
            before = len(self.origin_data)
            self.origin_data, removed = _filter_origin_data_by_excluded_datasets(
                self.origin_data, self.exclude_tokens
            )
            if removed > 0:
                print(
                    f"[ListwiseDataset:{mode}] exclude_datasets enabled: "
                    f"filtered rows {before} -> {len(self.origin_data)}, removed={removed}"
                )
        if self.include_tokens and self.include_enabled:
            before = len(self.origin_data)
            self.origin_data, removed = _filter_origin_data_by_included_datasets(
                self.origin_data, self.include_tokens
            )
            if removed > 0:
                print(
                    f"[ListwiseDataset:{mode}] include_datasets enabled: "
                    f"filtered rows {before} -> {len(self.origin_data)}, removed={removed}"
                )
            if self.canonicalize_dataset_alias:
                self.origin_data["dataset"] = self.origin_data["dataset"].map(_canonicalize_dataset_name)

        self.ms_repr_by_dsid = {}
        self.ms_scores_by_dsid = {}
        self.ms_model_list_by_dsid = {}
        self.ms_interaction_by_dsid = {}
        self.ms_repr_found_dsid = set()
        self.ms_repr_dim = 0
        if self.use_ms_spider_repr:
            if not self.ms_repr_dir or (not os.path.isdir(self.ms_repr_dir)):
                raise ValueError(
                    f"use_ms_spider_repr=True but ms_repr_dir is invalid: {self.ms_repr_dir}"
                )
            missing = 0
            for ds_name, ds_id in self.dataset2id.items():
                ms_arr = None
                ms_scores = None
                ms_models = None
                for cand in _dataset_alias_candidates(ds_name):
                    p = os.path.join(self.ms_repr_dir, f"{cand}.pt")
                    payload = _load_ms_payload(p)
                    if payload is None:
                        continue
                    arr = payload.get("ms_hidden", None)
                    if arr is not None:
                        ms_arr = np.asarray(arr, dtype=np.float32)
                    sc = payload.get("ms_scores", None)
                    if sc is not None:
                        ms_scores = np.asarray(sc, dtype=np.float32)
                    ml = payload.get("model_list", None)
                    if ml is not None:
                        ms_models = list(ml)
                    if ms_arr is not None:
                        self.ms_repr_found_dsid.add(ds_id)
                        break
                if ms_arr is None:
                    missing += 1
                    if self.ms_repr_only:
                        continue
                    ms_arr = np.zeros((10, self.ms_repr_dim if self.ms_repr_dim > 0 else 1024), dtype=np.float32)
                if self.ms_repr_dim == 0:
                    self.ms_repr_dim = int(ms_arr.shape[-1])
                self.ms_repr_by_dsid[ds_id] = torch.tensor(ms_arr, dtype=torch.float32)
                if ms_scores is not None:
                    self.ms_scores_by_dsid[ds_id] = torch.tensor(ms_scores, dtype=torch.float32)
                if ms_models is not None:
                    self.ms_model_list_by_dsid[ds_id] = ms_models
                    inter_map = {}
                    for i_m, m_name in enumerate(ms_models):
                        if i_m >= ms_arr.shape[0]:
                            break
                        m_key = _resolve_model_key(m_name, self.model2id, self.model_alias_map)
                        if m_key is None:
                            continue
                        mid = self.model2id[m_key]
                        inter_map[mid] = torch.tensor(ms_arr[i_m], dtype=torch.float32)
                    self.ms_interaction_by_dsid[ds_id] = inter_map
            if self.ms_repr_only:
                keep_names = {
                    name for name, dsid in self.dataset2id.items() if dsid in self.ms_repr_found_dsid
                }
                if self.canonicalize_dataset_alias:
                    keep_names = {_canonicalize_dataset_name(name) for name in keep_names}
                if self.exclude_tokens and self.exclude_enabled:
                    keep_names = {
                        name for name in keep_names
                        if _normalize_dataset_token(name) not in self.exclude_tokens
                    }
                if self.include_tokens and self.include_enabled:
                    keep_names = {
                        name for name in keep_names
                        if _normalize_dataset_token(name) in self.include_tokens
                    }
                before = len(self.origin_data)
                self.origin_data = self.origin_data[self.origin_data["dataset"].isin(keep_names)].copy()
                after = len(self.origin_data)
                print(
                    f"[ListwiseDataset:{mode}] ms_repr_only enabled: "
                    f"filtered rows {before} -> {after}, keep_datasets={len(keep_names)}"
                )
            print(
                f"[ListwiseDataset:{mode}] loaded ms_repr for {len(self.ms_repr_by_dsid)} datasets "
                f"(missing={missing}, dim={self.ms_repr_dim}) from {self.ms_repr_dir}"
            )

        self.ranklists, self.ds_stats = self._build_ranklists_and_stats()
        self.pseudo_ds_ids = list(self.ranklists.keys())

        # See note in TripletDataset: gate size-bucket emission on either
        # the size prior OR the size feature being requested.
        self.use_size_prior = bool(getattr(args, "use_size_prior", False)) or bool(getattr(args, "use_size_feature", True))
        if self.use_size_prior:
            self.size_edges = np.array(getattr(args, "size_bucket", []), dtype=float)
            self.use_unknown_bucket = True
            self.num_size_buckets = len(self.size_edges) + 1 + (1 if self.use_unknown_bucket else 0)
            self.unknown_bucket_id = len(self.size_edges) + 1 if self.use_unknown_bucket else None

            self.modelid2bucket = {}
            for name, mid in self.model2id.items():
                size = self.model2size.get(name, np.nan)
                bid = self._assign_size_bucket(size)
                self.modelid2bucket[mid] = bid

        # Family prior support
        self.use_family_prior = getattr(args, "use_family_prior", False)
        if self.use_family_prior:
            self.model2family, self.family2id = load_or_create_family_mappings(data_dir, self.model2id)
            self.num_families = len(self.family2id)
            self.unknown_family_id = self.family2id.get("unknown", self.num_families - 1)

            # Build model_id -> family_id mapping
            self.modelid2family = {}
            for name, mid in self.model2id.items():
                fam = self.model2family.get(name, "unknown")
                fid = self.family2id.get(fam, self.unknown_family_id)
                self.modelid2family[mid] = fid

        self.ds_ids: List[int] = list(self.ranklists.keys())

    def __len__(self) -> int:
        return len(self.ds_ids)

    def __getitem__(self, idx: int):
        pseudo_ds_id = self.pseudo_ds_ids[idx]
        t_id, ds_id = pseudo_ds_id
        arr = self.ranklists[pseudo_ds_id]   # list of (mid, mname, size, z, metric_id)

        M = len(arr)
        model_ids = []
        model_names = []
        size_buckets = []
        family_ids = []
        metric_ids = []
        z_vals = []

        for (mid, mname, size, z, metric_id) in arr:
            model_ids.append(mid)
            model_names.append(mname)
            metric_ids.append(metric_id)
            z_vals.append(z)

            if self.use_size_prior:
                bucket = self.modelid2bucket.get(mid, self.unknown_bucket_id)
                size_buckets.append(bucket)

            if self.use_family_prior:
                fid = self.modelid2family.get(mid, self.unknown_family_id)
                family_ids.append(fid)

        model_ids = torch.tensor(model_ids, dtype=torch.long)
        metric_ids = torch.tensor(metric_ids, dtype=torch.long)
        z_vals    = torch.tensor(z_vals, dtype=torch.float)

        if self.use_size_prior:
            size_buckets = torch.tensor(size_buckets, dtype=torch.long)
        else:
            size_buckets = None

        if self.use_family_prior:
            family_ids = torch.tensor(family_ids, dtype=torch.long)
        else:
            family_ids = None

        ds_emb = torch.tensor(
            _pack_dataset_input(self.dataset_vecs, self.dataset_desc_vecs, ds_id),
            dtype=torch.float,
        )
        ms_repr = self.ms_repr_by_dsid.get(ds_id) if self.use_ms_spider_repr else None
        if self.use_ms_spider_repr:
            inter_map = self.ms_interaction_by_dsid.get(ds_id, {})
            zero_vec = torch.zeros(self.ms_repr_dim, dtype=torch.float32)
            ms_interactions = torch.stack(
                [inter_map.get(mid, zero_vec) for mid in model_ids.tolist()],
                dim=0,
            )  # [M, D_ms]
        else:
            ms_interactions = None

        return {
            "task_id":   torch.tensor(t_id, dtype=torch.long),
            "ds_id":     torch.tensor(ds_id, dtype=torch.long),
            "ds_emb":    ds_emb,                   # [D_data]
            "ms_repr":   ms_repr,                  # [10, D_ms] or None
            "ms_interactions": ms_interactions,    # [M, D_ms] or None
            "model_ids": model_ids,                # [M]
            "metric_ids": metric_ids,              # [M]
            "model_names": model_names,            # list[str]
            "size_buckets": size_buckets,          # [M] or None
            "family_ids": family_ids,              # [M] or None
            "values":   z_vals,                    # [M] (z-score)
        }

    def _assign_size_bucket(self, size_val) -> int:
        """map size to bucket id. intervals: (-inf, e0), [e0,e1), ..., [eK-1, +inf)"""
        try:
            x = float(size_val)
        except (TypeError, ValueError):
            return self.unknown_bucket_id if self.use_unknown_bucket else 0
        if np.isnan(x) or x == 0.0:
            return self.unknown_bucket_id if self.use_unknown_bucket else 0
        bid = int(np.searchsorted(self.size_edges, x, side="right"))
        return bid

    def get_num_models(self) -> int:
        return len(self.model2id)

    def get_num_global_datasets(self) -> int:
        if hasattr(self, "num_global_datasets") and self.num_global_datasets > 0:
            return self.num_global_datasets
        return (max(self.dataset2id.values()) + 1) if self.dataset2id else 0

    def get_unknown_dataset_id(self) -> int:
        return int(getattr(self, "unknown_dataset_id", 0))

    def get_num_size_buckets(self) -> int:
        return self.num_size_buckets if self.use_size_prior else 0

    def get_num_families(self) -> int:
        return self.num_families if self.use_family_prior else 0

    def get_num_tasks(self) -> int:
        return len(self.task2id)

    def get_num_metrics(self) -> int:
        return len(self.metric2id)

    def _build_ranklists_and_stats(self):
        ranklists = {}
        ds_stats = {}

        if self.use_dataset_metric_key and ("metric" in self.origin_data.columns):
            grouped = self.origin_data.groupby(["task", "dataset", "metric"], sort=False)
        else:
            grouped = self.origin_data.groupby(["task", "dataset"], sort=False)

        for key, g in grouped:
            if len(key) == 3:
                task, dataset, group_metric = key
                ds_lookup_name = f"{dataset}||{group_metric}"
            else:
                task, dataset = key
                group_metric = "unknown_metric"
                ds_lookup_name = str(dataset)
            t_id = self.task2id[task]
            ds_id = _resolve_dataset_id(self.dataset2id, self.dataset_token2id, ds_lookup_name)
            if ds_id is None:
                continue

            vals = g["value"].astype(float).values
            vals_sorted_idx = np.argsort(vals)[::-1]  # descending
            vals_sorted = vals[vals_sorted_idx]

            # z-score normalization (within this (task,dataset))
            mean = float(vals_sorted.mean())
            std = float(vals_sorted.std()) if vals_sorted.std() > 1e-8 else 1.0
            z_vals = (vals_sorted - mean) / std

            ds_stats[(t_id, ds_id)] = (mean, std)

            arr = []
            for rank_i, idx2 in enumerate(vals_sorted_idx):
                row = g.iloc[idx2]
                mname = row["model"]
                metric_name = str(row.get("metric", group_metric))
                model_key = self.model_alias_map.get(_normalize_model_name(mname))
                if model_key is None:
                    model_key = self.model_alias_map.get(
                        re.sub(r"[^a-z0-9]+", "", _normalize_model_name(mname))
                    )
                mid = self.model2id.get(model_key) if model_key else None
                if mid is None:
                    continue
                size = self.model2size.get(model_key, np.nan)
                z = float(z_vals[rank_i])
                metric_id = _resolve_metric_id(self.metric2id, self.metric_token2id, metric_name)
                if metric_id is None:
                    metric_id = self.metric2id.get("unknown_metric", 0)
                arr.append((mid, model_key, size, z, int(metric_id)))

            if len(arr) >= 2:
                ranklists[(t_id, ds_id)] = arr

        return ranklists, ds_stats

def listwise_collate_fn(batch):
    """
    batch: List[dict], each dict comes from ListwiseDataset.__getitem__.

    return dict:
      - task_ids:      [B]
      - ds_ids:        [B]
      - dataset_embs:  [B, D_data]
      - ms_repr_batch: [B, 10, D_ms] or None
      - model_ids:     [N_total]
      - values:        [N_total]
      - size_buckets:  [N_total] or None
      - family_ids:    [N_total] or None
      - ds_ptr:        [B+1], the interval of the b-th dataset is [ds_ptr[b], ds_ptr[b+1])
      - model_names:   list[str] length = N_total
    """
    B = len(batch)

    task_ids = []
    ds_ids = []
    ds_embs = []
    ms_repr_list = []

    model_ids_list = []
    metric_ids_list = []
    values_list = []
    size_buckets_list = []
    family_ids_list = []
    model_names_list = []
    ms_interactions_list = []

    ds_ptr = [0]

    first_item = batch[0]
    use_size_prior = ("size_buckets" in first_item) and (first_item["size_buckets"] is not None)
    use_family_prior = ("family_ids" in first_item) and (first_item["family_ids"] is not None)
    use_ms_repr = ("ms_repr" in first_item) and (first_item["ms_repr"] is not None)
    use_ms_interactions = ("ms_interactions" in first_item) and (first_item["ms_interactions"] is not None)

    for item in batch:
        task_ids.append(item["task_id"])   # scalar tensor
        ds_ids.append(item["ds_id"])       # scalar tensor
        ds_embs.append(item["ds_emb"])     # [D_data]
        if use_ms_repr:
            ms_repr_list.append(item["ms_repr"])  # [10, D_ms]

        m_ids = item["model_ids"]          # [M]
        metric_ids_list.append(item["metric_ids"])  # [M]
        vals  = item["values"]             # [M]
        model_ids_list.append(m_ids)
        values_list.append(vals)
        model_names_list.extend(item["model_names"])
        if use_ms_interactions:
            # [M, D_ms]
            ms_interactions_list.append(item["ms_interactions"])

        if use_size_prior:
            size_buckets_list.append(item["size_buckets"])  # [M]

        if use_family_prior:
            family_ids_list.append(item["family_ids"])  # [M]

        ds_ptr.append(ds_ptr[-1] + m_ids.shape[0])

    # stack / cat
    task_ids = torch.stack(task_ids, dim=0)    # [B]
    ds_ids   = torch.stack(ds_ids, dim=0)      # [B]
    ds_embs  = torch.stack(ds_embs, dim=0)     # [B, D_data]
    if use_ms_repr:
        ms_repr_batch = torch.stack(ms_repr_list, dim=0)  # [B, 10, D_ms]
    else:
        ms_repr_batch = None
    if use_ms_interactions:
        ms_interactions_batch = torch.cat(ms_interactions_list, dim=0)  # [N_total, D_ms]
    else:
        ms_interactions_batch = None

    model_ids = torch.cat(model_ids_list, dim=0)   # [N_total]
    metric_ids = torch.cat(metric_ids_list, dim=0)  # [N_total]
    values    = torch.cat(values_list, dim=0)      # [N_total]
    ds_ptr    = torch.tensor(ds_ptr, dtype=torch.long)  # [B+1]

    if use_size_prior:
        size_buckets = torch.cat(size_buckets_list, dim=0)  # [N_total]
    else:
        size_buckets = None

    if use_family_prior:
        family_ids = torch.cat(family_ids_list, dim=0)  # [N_total]
    else:
        family_ids = None

    return {
        "task_ids":     task_ids,
        "ds_ids":       ds_ids,
        "dataset_embs": ds_embs,
        "ms_repr_batch": ms_repr_batch,
        "ms_interactions_batch": ms_interactions_batch,
        "model_ids":    model_ids,
        "metric_ids":   metric_ids,
        "values":       values,
        "size_buckets": size_buckets,
        "family_ids":   family_ids,
        "ds_ptr":       ds_ptr,
        "model_names":  model_names_list,
    }

def make_listwise_dataloader(
    dataset: ListwiseDataset,
    batch_size: int = 32,            # batch_size = number of datasets in each batch
    shuffle: bool = True,
    sampler=None,
    drop_last: bool = False,
    num_workers: int = 8,
    pin_memory: bool = True,
    persistent_workers: Optional[bool] = None,
) -> DataLoader:
    """
    List-wise DataLoader:
      - each batch contains several datasets;
      - use custom collate_fn, flatten the variable-length model list.
    """
    if persistent_workers is None:
        persistent_workers = num_workers > 0

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(shuffle and sampler is None),
        sampler=sampler,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        collate_fn=listwise_collate_fn,
    )

if __name__ == "__main__":
    args = dict(data_name="open-llm-leaderboard")
    dataset = PairwiseDataset(args)
    print(dataset.pairs_df.head())
    ## Write a test sample to test the build dataset function
