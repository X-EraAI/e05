import hashlib
import itertools
import json
import logging
import os
import re
import uuid
from pathlib import Path
from typing import Any

import hydra
import torch
import torch.distributed as dist
import pyarrow.parquet as pq
from omegaconf import DictConfig, ListConfig
from tqdm import tqdm

from e05.datasets.lerobot.episode_selection import (
    expand_episode_ranges,
    read_episode_tasks,
)
from e05.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from e05.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
from e05.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer
from e05.utils.config_resolvers import register_default_resolvers
from e05.utils.logging_config import get_logger, setup_logging

register_default_resolvers()
logger = get_logger(__name__)

DEFAULT_MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B"
DEFAULT_TOKENIZER_MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"
DEFAULT_CONTEXT_LEN = 128
DEFAULT_BATCH_SIZE = 64
PROJECT_ROOT = Path(__file__).resolve().parents[1]
_PLACEHOLDER_RE = re.compile(r"{([^}]+)}")
_ROBOTWIN_DESCRIPTION_OPTIONS_CACHE: dict[Path, list[str]] = {}


def _init_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 1, 0

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    if not dist.is_initialized():
        dist.init_process_group(backend=backend, init_method="env://")

    return True, dist.get_rank(), dist.get_world_size(), local_rank


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "y"}:
            return True
        if text in {"0", "false", "no", "n"}:
            return False
    raise ValueError(f"Cannot parse bool value: {value}")


def _iter_dataset_nodes(node: Any, path: str = "data"):
    if isinstance(node, DictConfig):
        if "dataset_dirs" in node and node.get("dataset_dirs") is not None:
            yield path, node
        for key, value in node.items():
            yield from _iter_dataset_nodes(value, f"{path}.{key}")
    elif isinstance(node, ListConfig):
        for idx, value in enumerate(node):
            yield from _iter_dataset_nodes(value, f"{path}[{idx}]")


def _collect_dataset_settings(data_cfg: DictConfig):
    dataset_specs: list[tuple[str, list[list[int]] | None]] = []
    seen_dataset_specs: set[tuple[str, tuple[tuple[int, int], ...] | None]] = set()
    cache_dirs: list[Path] = []
    context_lens = set()

    for node_path, node in _iter_dataset_nodes(data_cfg, path="data"):
        raw_dirs = node.get("dataset_dirs")
        if raw_dirs is None:
            continue

        cache_dir = node.get("text_embedding_cache_dir")
        if cache_dir is None or not str(cache_dir).strip():
            raise ValueError(
                f"Missing `text_embedding_cache_dir` for dataset node `{node_path}` "
                "(this node defines `dataset_dirs`)."
            )

        for ds in raw_dirs:
            ds_str = os.path.normpath(str(ds))
            raw_ranges = node.get("episode_ranges")
            episode_ranges = None
            range_key = None
            if raw_ranges is not None:
                episode_ranges = [
                    [int(episode_range[0]), int(episode_range[1])]
                    for episode_range in raw_ranges
                ]
                range_key = tuple(
                    (episode_range[0], episode_range[1])
                    for episode_range in episode_ranges
                )
            spec_key = (ds_str, range_key)
            if spec_key not in seen_dataset_specs:
                seen_dataset_specs.add(spec_key)
                dataset_specs.append((ds_str, episode_ranges))

        cache_dir_path = Path(str(cache_dir)).expanduser()
        if cache_dir_path not in cache_dirs:
            cache_dirs.append(cache_dir_path)

        context_len = node.get("context_len")
        if context_len is not None:
            context_lens.add(int(context_len))

        logger.info("Discovered dataset node `%s` with %d dataset_dirs.", node_path, len(raw_dirs))

    return dataset_specs, cache_dirs, context_lens


def _resolve_context_len(context_lens: set[int]) -> int:
    if len(context_lens) != 1:
        raise ValueError(
            f"Found multiple context_len values in data config: {sorted(context_lens)}. "
            "Please keep them consistent."
        )
    return next(iter(context_lens))


def _read_unique_prompts(
    dataset_specs: list[tuple[str, list[list[int]] | None]],
) -> list[str]:
    prompts: list[str] = []
    seen = set()
    total_task_rows = 0

    def add_task(task: str) -> None:
        nonlocal total_task_rows
        prompt = DEFAULT_PROMPT.format(task=task)
        total_task_rows += 1
        if prompt not in seen:
            seen.add(prompt)
            prompts.append(prompt)

    for ds_dir, episode_ranges in dataset_specs:
        if episode_ranges is None:
            tasks_path = Path(ds_dir) / "meta" / "tasks.jsonl"
            if tasks_path.exists():
                with tasks_path.open("r", encoding="utf-8") as f:
                    for line_idx, line in enumerate(f, start=1):
                        line = line.strip()
                        if not line:
                            continue
                        record = json.loads(line)
                        if "task" not in record:
                            raise KeyError(f"Missing `task` field at {tasks_path}:{line_idx}")
                        add_task(str(record["task"]))
            else:
                # Xera v3 exports task metadata as a parquet table instead
                # of the standard tasks.jsonl.  It is still the complete
                # task vocabulary and should be treated identically here.
                parquet_path = Path(ds_dir) / "meta" / "tasks.parquet"
                if not parquet_path.exists():
                    raise FileNotFoundError(f"Missing tasks metadata: {tasks_path} or {parquet_path}")
                for row in pq.read_table(parquet_path).to_pylist():
                    task = row.get("task", row.get("instruction"))
                    if task is None:
                        raise KeyError(f"Missing `task` field at {parquet_path}")
                    add_task(str(task))
        else:
            episode_indices = expand_episode_ranges(episode_ranges)
            assert episode_indices is not None
            tasks = read_episode_tasks(ds_dir, episode_indices)
            logger.info(
                "Selected %d episodes and %d unique task instructions from %s.",
                len(episode_indices),
                len(tasks),
                ds_dir,
            )
            for task in tasks:
                add_task(task)

    logger.info(
        "Loaded %d task rows from %d datasets, deduplicated to %d prompts.",
        total_task_rows,
        len(dataset_specs),
        len(prompts),
    )
    return prompts


def _resolve_project_path(path_value: Any) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(str(path_value))))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _expand_robotwin_parameter_values(
    raw_values: Any,
    *,
    objects_description_dir: Path,
) -> list[str]:
    if not isinstance(raw_values, (list, tuple, ListConfig)):
        raise TypeError(
            "RoboTwin unseen parameter values must be a list, "
            f"got {type(raw_values).__name__}"
        )

    values: list[str] = []
    seen: set[str] = set()
    for raw_value in raw_values:
        value = str(raw_value)
        if any(char in value for char in "*?["):
            matches = sorted(objects_description_dir.glob(f"{value}.json"))
            if not matches:
                raise FileNotFoundError(
                    "RoboTwin unseen parameter pattern matched no object descriptions: "
                    f"{value!r} under {objects_description_dir}"
                )
            expanded = [
                match.relative_to(objects_description_dir).with_suffix("").as_posix()
                for match in matches
            ]
        else:
            expanded = [value]

        for expanded_value in expanded:
            if expanded_value not in seen:
                seen.add(expanded_value)
                values.append(expanded_value)
    return values


def _robotwin_template_matches(
    template: str,
    parameter_keys: set[str],
) -> bool:
    placeholders = set(_PLACEHOLDER_RE.findall(template))
    if placeholders == parameter_keys:
        return True

    arm_keys = {
        key for key in parameter_keys if len(key) == 1 and "a" <= key <= "z"
    }
    return bool(
        arm_keys
        and not placeholders.intersection(arm_keys)
        and placeholders.union(arm_keys) == parameter_keys
    )


def _robotwin_replacement_options(
    *,
    key: str,
    value: str,
    objects_description_dir: Path,
    instruction_type: str = "unseen",
) -> list[str]:
    description_path = objects_description_dir / f"{value}.json"
    if description_path.is_file():
        cached = _ROBOTWIN_DESCRIPTION_OPTIONS_CACHE.get(description_path)
        if cached is not None:
            return cached
        with description_path.open("r", encoding="utf-8") as f:
            description_data = json.load(f)
        descriptions = description_data.get(instruction_type) or description_data.get("seen")
        if not isinstance(descriptions, list) or not descriptions:
            raise ValueError(
                "RoboTwin object description must define a non-empty `unseen` "
                f"or `seen` list: {description_path}"
            )
        options = [f"the {str(description)}" for description in descriptions]
        _ROBOTWIN_DESCRIPTION_OPTIONS_CACHE[description_path] = options
        return options

    if "/" in value or "\\" in value:
        raise FileNotFoundError(
            f"RoboTwin object description not found for parameter value {value!r}: "
            f"{description_path}"
        )
    if len(key) == 1 and "a" <= key <= "z":
        return [f"the {value} arm"]
    return [value]


def _expand_robotwin_unseen_template(
    template: str,
    parameters: dict[str, str],
    *,
    objects_description_dir: Path,
    instruction_type: str = "unseen",
) -> list[str]:
    keys = list(parameters)
    replacement_domains = [
        _robotwin_replacement_options(
            key=key,
            value=parameters[key],
            objects_description_dir=objects_description_dir,
            instruction_type=instruction_type,
        )
        for key in keys
    ]

    instructions: list[str] = []
    for replacements in itertools.product(*replacement_domains):
        instruction = template
        for key, replacement in zip(keys, replacements):
            instruction = instruction.replace("{" + key + "}", replacement)
        instructions.append(instruction)
    return instructions


def _read_robotwin_eval_unseen_prompts(eval_cfg: Any) -> list[str]:
    if not isinstance(eval_cfg, (dict, DictConfig)):
        raise TypeError(
            "`robotwin_eval_unseen` must be a mapping, "
            f"got {type(eval_cfg).__name__}"
        )

    robotwin_root = _resolve_project_path(eval_cfg.get("root", "./third_party/RoboTwin"))
    instruction_type = str(eval_cfg.get("instruction_type", "unseen")).strip().lower()
    if instruction_type not in {"seen", "unseen"}:
        raise ValueError("RoboTwin evaluation instruction_type must be 'seen' or 'unseen'")
    instruction_dir = robotwin_root / "description" / "task_instruction"
    objects_description_dir = robotwin_root / "description" / "objects_description"
    task_parameter_values = eval_cfg.get("task_parameter_values")
    task_parameter_records: dict[str, list[dict[str, str]]] | None = None
    if task_parameter_values is None:
        # Full RoboTwin evaluation has many object variants.  Instead of
        # maintaining a large hand-written parameter table, derive the
        # domains from the official replay scene metadata.  The metadata uses
        # keys such as ``{A}``, while the template matcher expects ``A``.
        scene_info_root = _resolve_project_path(
            eval_cfg.get(
                "scene_info_root",
                "./data/robotwin2.0/robotwin_official_replay",
            )
        )
        task_names = eval_cfg.get("task_names")
        if not isinstance(task_names, (list, tuple, ListConfig)) or not task_names:
            raise ValueError(
                "`robotwin_eval_unseen.task_names` must be a non-empty list "
                "when task_parameter_values is omitted"
            )
        settings = eval_cfg.get("settings", ["clean", "randomized"])
        if not isinstance(settings, (list, tuple, ListConfig)) or not settings:
            raise ValueError("`robotwin_eval_unseen.settings` must be a non-empty list")

        derived: dict[str, dict[str, list[str]]] = {}
        task_parameter_records = {}
        for raw_task_name in task_names:
            task_name = str(raw_task_name)
            domains: dict[str, set[str]] = {}
            records: set[tuple[tuple[str, str], ...]] = set()
            for raw_setting in settings:
                scene_path = scene_info_root / task_name / str(raw_setting) / "scene_info.json"
                if not scene_path.is_file():
                    raise FileNotFoundError(
                        f"Missing RoboTwin scene info for unseen cache generation: {scene_path}"
                    )
                with scene_path.open("r", encoding="utf-8") as f:
                    scene_data = json.load(f)
                if not isinstance(scene_data, dict):
                    raise ValueError(f"Invalid scene info mapping: {scene_path}")
                for episode_data in scene_data.values():
                    info = episode_data.get("info", {}) if isinstance(episode_data, dict) else {}
                    if not isinstance(info, dict):
                        continue
                    for raw_key, raw_value in info.items():
                        key = str(raw_key).strip("{}")
                        domains.setdefault(key, set()).add(str(raw_value))
                    records.add(
                        tuple(
                            sorted(
                                (str(key).strip("{}"), str(value))
                                for key, value in info.items()
                            )
                        )
                    )
            derived[task_name] = {
                key: sorted(values) for key, values in sorted(domains.items())
            }
            task_parameter_records[task_name] = [dict(record) for record in sorted(records)]
        task_parameter_values = derived

    if not isinstance(task_parameter_values, (dict, DictConfig)) or not task_parameter_values:
        raise ValueError("`robotwin_eval_unseen.task_parameter_values` must be a non-empty mapping")

    prompts: list[str] = []
    seen_prompts: set[str] = set()
    for task_name, raw_parameter_domains in task_parameter_values.items():
        if not isinstance(raw_parameter_domains, (dict, DictConfig)):
            raise TypeError(
                f"Parameter domains for RoboTwin task {task_name!r} must be a mapping"
            )

        instruction_path = instruction_dir / f"{task_name}.json"
        if not instruction_path.is_file():
            raise FileNotFoundError(
                f"RoboTwin task instruction file not found: {instruction_path}"
            )
        with instruction_path.open("r", encoding="utf-8") as f:
            instruction_data = json.load(f)
        templates = instruction_data.get(instruction_type)
        if not isinstance(templates, list) or not templates:
            raise ValueError(
                f"RoboTwin task instruction file has no {instruction_type} templates: {instruction_path}"
            )

        # Accept both the explicit-config spelling (``A``) and the scene-info
        # spelling (``{A}``).
        parameter_keys = [str(key).strip("{}") for key in raw_parameter_domains]
        if task_parameter_records is not None:
            # Preserve object/arm co-occurrence from scene_info.  Independent
            # Cartesian products can create hundreds of thousands of
            # impossible combinations for the full 50-task benchmark.
            parameter_combinations = (
                tuple(record.get(key, "") for key in parameter_keys)
                for record in task_parameter_records.get(str(task_name), [])
            )
        else:
            parameter_domains = [
                _expand_robotwin_parameter_values(
                    raw_parameter_domains[key_name],
                    objects_description_dir=objects_description_dir,
                )
                for key_name in raw_parameter_domains
            ]
            parameter_combinations = itertools.product(*parameter_domains)
        task_prompt_count_before = len(prompts)
        for parameter_values in parameter_combinations:
            parameters = dict(zip(parameter_keys, parameter_values))
            for template_value in templates:
                template = str(template_value)
                if not _robotwin_template_matches(template, set(parameters)):
                    continue
                for instruction in _expand_robotwin_unseen_template(
                    template,
                    parameters,
                    objects_description_dir=objects_description_dir,
                    instruction_type=instruction_type,
                ):
                    prompt = DEFAULT_PROMPT.format(task=instruction)
                    if prompt not in seen_prompts:
                        seen_prompts.add(prompt)
                        prompts.append(prompt)

        logger.info(
            "Generated %d unique RoboTwin %s evaluation prompts for task `%s`.",
            len(prompts) - task_prompt_count_before,
            instruction_type,
            task_name,
        )

    logger.info(
        "Generated %d unique RoboTwin %s evaluation prompts across %d tasks.",
        len(prompts),
        instruction_type,
        len(task_parameter_values),
    )
    return prompts


def _merge_unique_prompts(*prompt_groups: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for prompts in prompt_groups:
        for prompt in prompts:
            if prompt not in seen:
                seen.add(prompt)
                merged.append(prompt)
    return merged


def _get_override_prompt(override_instruction: Any) -> str | None:
    if override_instruction is None:
        return None
    task = str(override_instruction).strip()
    if task == "":
        return None
    return DEFAULT_PROMPT.format(task=task)


def _model_id_to_enc_id(model_id: str) -> str:
    base = str(model_id).split("/")[-1]
    enc_id = re.sub(r"[^a-z0-9]+", "", base.lower())
    return enc_id or "textenc"


def _atomic_torch_save(payload: dict[str, torch.Tensor], output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.parent / f".{output_path.name}.tmp.{uuid.uuid4().hex}"
    torch.save(payload, str(tmp_path))
    os.replace(tmp_path, output_path)


def _scan_cache_filenames(
    cache_dir: Path,
    *,
    rank: int,
    context_len: int,
    enc_id: str,
) -> set[str]:
    """Read existing cache names once, avoiding millions of network stats.

    ``Path.exists()`` for every prompt is prohibitively expensive on network
    filesystems.  A single directory enumeration followed by in-memory set
    membership removes that per-prompt metadata round trip.
    """
    logger.info("Scanning existing text cache directory (rank=%d): %s", rank, cache_dir)
    names: set[str] = set()
    try:
        with os.scandir(cache_dir) as entries:
            scanned = 0
            for entry in entries:
                scanned += 1
                # Do not call is_file(): its stat can reintroduce network
                # metadata requests. Cache entries are regular files named by
                # a sha256 hash and the encoder suffix.
                name = entry.name
                if name.endswith(f".t5_len{context_len}.{enc_id}.pt"):
                    names.add(name)
                if scanned % 500_000 == 0:
                    logger.info(
                        "Cache scan progress (rank=%d): entries=%d matches=%d",
                        rank,
                        scanned,
                        len(names),
                    )
    except FileNotFoundError:
        cache_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Finished scanning text cache directory (rank=%d): %s files=%d",
        rank,
        cache_dir,
        len(names),
    )
    return names


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig):
    setup_logging(log_level=logging.INFO)

    is_distributed, rank, world_size, local_rank = _init_distributed()
    if is_distributed and rank == 0:
        logger.info("Distributed enabled: world_size=%d", world_size)
    if (not is_distributed) and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        logger.info(
            "Multi-GPU available. To use it, run: torchrun --standalone --nproc_per_node=%d scripts/precompute_text_embeds.py",
            torch.cuda.device_count(),
        )

    overwrite = _to_bool(cfg.get("overwrite", True))
    model_cfg = cfg.model
    if model_cfg is None:
        raise ValueError("`cfg.model` is required.")
    if cfg.data is None:
        raise ValueError("`cfg.data` is required.")

    dataset_specs, cache_dirs, context_lens = _collect_dataset_settings(cfg.data)
    if not cache_dirs:
        raise ValueError("No `text_embedding_cache_dir` found under `cfg.data`.")

    context_len = _resolve_context_len(context_lens)
    override_prompt = _get_override_prompt(cfg.get("override_instruction"))
    eval_prompts_file = cfg.get("eval_prompts_file")
    if eval_prompts_file is not None:
        prompts = json.loads(Path(str(eval_prompts_file)).read_text())
        if not isinstance(prompts, list) or not all(isinstance(p, str) for p in prompts):
            raise ValueError("eval_prompts_file must contain a JSON list of complete prompts")
        prompts = list(dict.fromkeys(prompts))
    elif override_prompt is not None:
        prompts = [override_prompt]
        logger.info("Using override_instruction; skipping dataset scan and encoding exactly 1 prompt.")
    else:
        if not dataset_specs:
            raise ValueError("No `dataset_dirs` found under `cfg.data`.")
        prompts = _read_unique_prompts(dataset_specs)
        robotwin_eval_cfgs = []
        unseen_cfg = cfg.get("robotwin_eval_unseen")
        # Existing task files describe the unseen parameter domains. Reuse
        # those same domains for clean/seen templates as well; both phases
        # sample from the same episode-specific object/arm parameters.
        if unseen_cfg is not None and cfg.get("robotwin_eval_seen") is None:
            seen_cfg = dict(unseen_cfg)
            seen_cfg["instruction_type"] = "seen"
            robotwin_eval_cfgs.append(seen_cfg)
        for config_key, instruction_type in (
            ("robotwin_eval_seen", "seen"),
            ("robotwin_eval_unseen", "unseen"),
        ):
            eval_cfg = cfg.get(config_key)
            if eval_cfg is not None:
                # Keep the existing config names while sharing one expansion
                # implementation for both official evaluation phases.
                eval_cfg = dict(eval_cfg)
                eval_cfg.setdefault("instruction_type", instruction_type)
                robotwin_eval_cfgs.append(eval_cfg)
        if robotwin_eval_cfgs:
            eval_prompts = [
                _read_robotwin_eval_unseen_prompts(eval_cfg)
                for eval_cfg in robotwin_eval_cfgs
            ]
            prompts = _merge_unique_prompts(prompts, *eval_prompts)
    if not prompts:
        logger.warning("No prompts found; nothing to do.")
        return

    if torch.cuda.is_available():
        device = f"cuda:{local_rank}" if is_distributed else "cuda"
    else:
        device = "cpu"
    torch_dtype = torch.bfloat16
    model_id = str(model_cfg.get("model_id", DEFAULT_MODEL_ID))
    tokenizer_model_id = str(model_cfg.get("tokenizer_model_id", DEFAULT_TOKENIZER_MODEL_ID))
    redirect_common_files = bool(model_cfg.get("redirect_common_files", True))
    enc_id = _model_id_to_enc_id(model_id)

    logger.info(
        "Preparing text encoder with model_id=%s tokenizer_model_id=%s device=%s dtype=%s context_len=%d overwrite=%s",
        model_id,
        tokenizer_model_id,
        device,
        torch_dtype,
        context_len,
        overwrite,
    )

    stats = {
        str(cache_dir): {"new": 0, "overwrite": 0, "skip": 0}
        for cache_dir in cache_dirs
    }

    prompts = prompts[rank::world_size] if is_distributed else prompts

    for cache_dir in cache_dirs:
        cache_dir.mkdir(parents=True, exist_ok=True)

    if not overwrite:
        if eval_prompts_file is None:
            existing_cache_names = {
                str(cache_dir): _scan_cache_filenames(
                    cache_dir, rank=rank, context_len=context_len, enc_id=enc_id,
                )
                for cache_dir in cache_dirs
            }
        else:
            # Evaluation requests are small; avoid scanning the training cache.
            filenames = {
                f"{hashlib.sha256(prompt.encode('utf-8')).hexdigest()}.t5_len{context_len}.{enc_id}.pt"
                for prompt in prompts
            }
            existing_cache_names = {
                str(directory): {name for name in filenames if (directory / name).is_file()}
                for directory in cache_dirs
            }
        fully_cached_local = 0
        prompts_to_encode: list[str] = []
        for prompt in prompts:
            hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            filename = f"{hashed}.t5_len{context_len}.{enc_id}.pt"
            fully_cached = True
            for cache_dir in cache_dirs:
                if filename not in existing_cache_names[str(cache_dir)]:
                    fully_cached = False
                    break
            if fully_cached:
                fully_cached_local += 1
                for cache_dir in cache_dirs:
                    stats[str(cache_dir)]["skip"] += 1
            else:
                prompts_to_encode.append(prompt)

        prompts = prompts_to_encode

        fully_cached_global = fully_cached_local
        to_encode_global = len(prompts)
        if is_distributed:
            reduce_device = torch.device(device) if device.startswith("cuda") else torch.device("cpu")
            count_tensor = torch.tensor([fully_cached_local, len(prompts)], device=reduce_device, dtype=torch.long)
            dist.all_reduce(count_tensor, op=dist.ReduceOp.SUM)
            fully_cached_global = int(count_tensor[0].item())
            to_encode_global = int(count_tensor[1].item())

        if (not is_distributed) or rank == 0:
            logger.info(
                "overwrite=false: fully cached prompts=%d, prompts to encode=%d",
                fully_cached_global,
                to_encode_global,
            )

    if not is_distributed and not prompts:
        logger.info("All requested prompts are cached; no text encoder needed.")
        return

    text_config, tokenizer_config = _resolve_configs(
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        redirect_common_files=redirect_common_files,
    )
    text_config.download_if_necessary()
    tokenizer_config.download_if_necessary()

    text_encoder = _load_registered_model(
        text_config.path,
        "wan_video_text_encoder",
        torch_dtype=torch_dtype,
        device=device,
    ).eval()
    tokenizer = HuggingfaceTokenizer(
        name=tokenizer_config.path,
        seq_len=context_len,
        clean="whitespace",
    )

    logger.info("Writing caches to %d directories.", len(cache_dirs))
    prompts_encoded_local = len(prompts)
    prompts_encoded_global = prompts_encoded_local
    if is_distributed:
        reduce_device = torch.device(device) if device.startswith("cuda") else torch.device("cpu")
        count_tensor = torch.tensor([prompts_encoded_local], device=reduce_device, dtype=torch.long)
        dist.all_reduce(count_tensor, op=dist.ReduceOp.SUM)
        prompts_encoded_global = int(count_tensor.item())

    over_length_prompts = 0
    with tqdm(
        total=len(prompts),
        desc=f"Encoding prompts (rank {rank}/{world_size})" if is_distributed else "Encoding prompts",
        unit="prompt",
        dynamic_ncols=True,
        disable=is_distributed and rank != 0,
    ) as pbar:
        with torch.no_grad():
            for start in range(0, len(prompts), DEFAULT_BATCH_SIZE):
                batch_prompts = prompts[start : start + DEFAULT_BATCH_SIZE]
                ids, mask = tokenizer(batch_prompts, return_mask=True, add_special_tokens=True)
                ids = ids.to(device)
                mask = mask.to(device=device, dtype=torch.bool)
                over_length_prompts += int(mask.all(dim=1).sum().item())
                context = text_encoder(ids, mask)

                for i, prompt in enumerate(batch_prompts):
                    hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                    context_i = context[i].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                    mask_i = mask[i].detach().to(device="cpu", dtype=torch.bool).contiguous()
                    payload = {
                        "context": context_i,
                        "mask": mask_i,
                    }

                    for cache_dir in cache_dirs:
                        cache_path = cache_dir / f"{hashed}.t5_len{context_len}.{enc_id}.pt"
                        key = str(cache_dir)
                        if cache_path.exists() and not overwrite:
                            stats[key]["skip"] += 1
                            continue

                        if cache_path.exists():
                            stats[key]["overwrite"] += 1
                        else:
                            stats[key]["new"] += 1

                        _atomic_torch_save(payload, cache_path)

                pbar.update(len(batch_prompts))

    over_length_global = over_length_prompts
    if is_distributed:
        reduce_device = torch.device(device) if device.startswith("cuda") else torch.device("cpu")
        over_tensor = torch.tensor([over_length_prompts], device=reduce_device, dtype=torch.long)
        dist.all_reduce(over_tensor, op=dist.ReduceOp.SUM)
        over_length_global = int(over_tensor.item())

        counts_tensor = torch.tensor(
            [
                [stats[str(cache_dir)]["new"], stats[str(cache_dir)]["overwrite"], stats[str(cache_dir)]["skip"]]
                for cache_dir in cache_dirs
            ],
            device=reduce_device,
            dtype=torch.long,
        )
        dist.all_reduce(counts_tensor, op=dist.ReduceOp.SUM)
        if rank == 0:
            for idx, cache_dir in enumerate(cache_dirs):
                key = str(cache_dir)
                stats[key]["new"] = int(counts_tensor[idx, 0].item())
                stats[key]["overwrite"] = int(counts_tensor[idx, 1].item())
                stats[key]["skip"] = int(counts_tensor[idx, 2].item())

    if (not is_distributed) or rank == 0:
        logger.info("Finished precomputing text embeddings.")
        logger.info(
            "Over-length prompts (mask all True, i.e. no padding after truncation/max_length=%d): %d/%d",
            context_len,
            over_length_global,
            prompts_encoded_global,
        )
        for cache_dir in cache_dirs:
            key = str(cache_dir)
            logger.info(
                "Cache dir: %s | new=%d overwrite=%d skip=%d",
                key,
                stats[key]["new"],
                stats[key]["overwrite"],
                stats[key]["skip"],
            )

    if is_distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
