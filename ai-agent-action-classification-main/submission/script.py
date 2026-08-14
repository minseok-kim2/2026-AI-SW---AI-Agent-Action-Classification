import gc
import json
import math
import random
import re
import shutil
import tempfile
import time
import unicodedata

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as scipy_sparse
import torch

from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup
)




ACTION_NAMES = [
    "apply_patch",
    "ask_user",
    "edit_file",
    "glob_pattern",
    "grep_search",
    "lint_or_typecheck",
    "list_directory",
    "plan_task",
    "read_file",
    "respond_only",
    "run_bash",
    "run_tests",
    "web_search",
    "write_file"
]

RECENT_ACTION_N = 6
RECENT_HISTORY_ITEMS_N = 8
RECENT_USER_N = 3

META_COLUMNS = [
    "last_action",
    "prev_action",
    "prev2_action",
    "last_action_pair",
    "last_action_triple",
    "last_result_type",
    "last_success_flag",
    "last_args_key_signature",
    "primary_prompt_hint",
    "prompt_hint_signature",
    "last_action_hint_cross",
    "user_tier",
    "language_pref",
    "git_dirty",
    "last_ci_status",
    "dominant_lang",
    "history_len_bucket",
    "turn_index_bucket",
    "turn_index_exact",
    "step_index_bucket",
    "step_index_exact",
    "open_files_bucket",
    "budget_bucket",
    "elapsed_bucket",
    "workspace_loc_bucket",
    "has_history"
]


def _safe_text(value):
    if value is None:
        return ""
    return str(value)


def _safe_json_text(value):
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True
        )
    except Exception:
        return _safe_text(value)


def _sanitize_token(value):
    text = _safe_text(value).lower().strip()
    text = re.sub(r"[^0-9a-zA-Z가-힣_]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text if text else "none"


def _get_assistant_actions(history):
    actions = []
    if isinstance(history, list):
        for item in history:
            if (
                isinstance(item, dict)
                and item.get("role") == "assistant_action"
            ):
                actions.append(item)
    return actions


def _get_user_items(history):
    items = []
    if isinstance(history, list):
        for item in history:
            if (
                isinstance(item, dict)
                and item.get("role") == "user"
            ):
                items.append(item)
    return items


def _get_action_at(history, reverse_index=1):
    actions = _get_assistant_actions(history)
    if len(actions) < reverse_index:
        return {}
    item = actions[-reverse_index]
    return item if isinstance(item, dict) else {}


def _get_action_name_at(history, reverse_index=1):
    item = _get_action_at(history, reverse_index)
    return _safe_text(item.get("name", "none")) or "none"


def _get_action_args_at(history, reverse_index=1):
    item = _get_action_at(history, reverse_index)
    return item.get("args", {})


def _get_action_result_at(history, reverse_index=1):
    item = _get_action_at(history, reverse_index)
    return _safe_text(item.get("result_summary", ""))


def _get_user_text_at(history, reverse_index=1):
    users = _get_user_items(history)
    if len(users) < reverse_index:
        return ""
    return _safe_text(users[-reverse_index].get("content", ""))


def _get_recent_user_text(history, n=RECENT_USER_N):
    users = _get_user_items(history)
    parts = []
    for item in users[-n:]:
        content = _safe_text(item.get("content", "")).strip()
        if content:
            parts.append(content)
    return " ".join(parts)


def _get_last_args_key_signature(history):
    args = _get_action_args_at(history, 1)
    if not isinstance(args, dict) or len(args) == 0:
        return "args_none"
    keys = sorted(_sanitize_token(key) for key in args.keys())
    return "args_" + "__".join(keys)


def _get_last_args_text(history):
    args = _get_action_args_at(history, 1)
    signature = _get_last_args_key_signature(history)
    return (
        "[ARGS_KEYS] " + signature
        + " [ARGS_VALUE] " + _safe_json_text(args)
    )


def _get_last_success_flag(result_summary):
    text = _safe_text(result_summary).lower()
    if text.strip() == "":
        return "none"
    if re.search(
        r"fail|error|exception|traceback|not found|missing|"
        r"denied|invalid|timeout|실패|오류|에러|없음|못 찾",
        text
    ):
        return "failed"
    if re.search(
        r"\bok\b|pass|passed|success|green|found|patched|"
        r"created|written|updated|completed|성공|완료|통과|찾음",
        text
    ):
        return "success"
    return "unknown"


def _get_result_type(result_summary):
    text = _safe_text(result_summary).lower().strip()
    if text == "":
        return "result_none"
    patterns = [
        ("result_test_pass", r"pass|passed|green|\d+\/\d+|테스트.*통과"),
        ("result_test_fail", r"test.*fail|failed test|테스트.*실패"),
        ("result_error", r"error|exception|traceback|에러|오류"),
        ("result_not_found", r"not found|no matches|0 occurrences|못 찾|없음"),
        ("result_found", r"found|occurrence|matches|검색 결과|찾음"),
        ("result_changed", r"patch|patched|updated|modified|replaced|변경|수정"),
        ("result_created", r"created|written|saved|생성|작성|저장"),
        ("result_listed", r"files|directories|entries|목록|디렉토리"),
        ("result_ok", r"\bok\b|success|completed|완료|성공")
    ]
    for label, pattern in patterns:
        if re.search(pattern, text):
            return label
    return "result_other"


def _get_meta_value(meta, key, default=None):
    if isinstance(meta, dict):
        return meta.get(key, default)
    return default


def _get_workspace_value(meta, key, default=None):
    if not isinstance(meta, dict):
        return default
    workspace = meta.get("workspace", {})
    if not isinstance(workspace, dict):
        return default
    return workspace.get(key, default)


def _get_dominant_lang(meta):
    language_mix = _get_workspace_value(meta, "language_mix", {})
    if isinstance(language_mix, dict) and len(language_mix) > 0:
        return _safe_text(max(language_mix, key=language_mix.get))
    return "unknown"


def _get_open_files(meta):
    value = _get_workspace_value(meta, "open_files", [])
    return value if isinstance(value, list) else []


def _get_open_files_text(meta):
    parts = []
    for item in _get_open_files(meta):
        if isinstance(item, dict):
            raw = " ".join(_safe_text(v) for v in item.values())
        else:
            raw = _safe_text(item)
        if raw.strip():
            parts.append(raw)
            suffix = raw.rsplit(".", 1)[-1].lower() if "." in raw else "none"
            parts.append("FILE_EXT_" + _sanitize_token(suffix))
    return " ".join(parts)


def _extract_step_index(record_id):
    match = re.search(r"-step_(\d+)$", _safe_text(record_id))
    if match:
        return int(match.group(1))
    return 0


def _get_prompt_hints(prompt):
    text = _safe_text(prompt).lower()
    hints = []
    rules = [
        ("HINT_READ_FILE", r"\b(read|open|show|view|inspect|look at|contents?)\b|열어|읽어|보여|내용 확인|살펴"),
        ("HINT_GREP_SEARCH", r"\b(grep|search|find|where|usage|usages|reference|references|occurrence|contains|match)\b|검색|찾아|어디서|사용되는|참조|포함"),
        ("HINT_GLOB_PATTERN", r"\b(glob|pattern|extension|filename|file names?)\b|\*\.|파일명|확장자|패턴|모든 .+ 파일"),
        ("HINT_LIST_DIRECTORY", r"\b(list|directory|folder|tree|ls|structure)\b|목록|폴더|디렉토리|트리|구조"),
        ("HINT_EDIT_FILE", r"\b(edit|change|modify|fix|update|rename|replace|refactor)\b|수정|바꿔|고쳐|변경|업데이트|이름 바꿔|리팩터"),
        ("HINT_APPLY_PATCH", r"\b(apply patch|patch|diff|hunk)\b|패치|디프"),
        ("HINT_WRITE_FILE", r"\b(create|write|save|new file|generate file)\b|새 파일|파일 생성|작성해|저장해"),
        ("HINT_RUN_TESTS", r"\b(test|tests|pytest|jest|spec|coverage|unittest)\b|테스트|시험 실행"),
        ("HINT_LINT_TYPE", r"\b(lint|typecheck|type check|mypy|pyright|eslint|tsc|static check)\b|린트|타입체크|타입 검사|정적 검사"),
        ("HINT_RUN_BASH", r"\b(run|execute|command|bash|shell|terminal|install|build|compile)\b|명령어|터미널|실행해|설치|빌드|컴파일"),
        ("HINT_WEB_SEARCH", r"\b(web|internet|online|latest|official docs?|documentation online)\b|웹 검색|인터넷|최신 정보|공식 문서 검색"),
        ("HINT_ASK_USER", r"\b(ask|clarify|confirm with user|which one|need more information)\b|사용자에게 물어|질문해|확인 받아|선택 물어"),
        ("HINT_PLAN_TASK", r"\b(plan|steps|roadmap|todo|strategy|approach)\b|계획|단계|순서|할 일|전략"),
        ("HINT_RESPOND_ONLY", r"\b(explain|summarize|answer|final response|wrap up|done)\b|설명|요약|정리해줘|답변|마무리"),
    ]
    for hint, pattern in rules:
        if re.search(pattern, text):
            hints.append(hint)
    return hints if hints else ["HINT_NONE"]


def _get_primary_prompt_hint(prompt):
    hints = _get_prompt_hints(prompt)
    priority = [
        "HINT_RUN_TESTS",
        "HINT_LINT_TYPE",
        "HINT_WEB_SEARCH",
        "HINT_GLOB_PATTERN",
        "HINT_LIST_DIRECTORY",
        "HINT_GREP_SEARCH",
        "HINT_READ_FILE",
        "HINT_APPLY_PATCH",
        "HINT_WRITE_FILE",
        "HINT_EDIT_FILE",
        "HINT_PLAN_TASK",
        "HINT_ASK_USER",
        "HINT_RESPOND_ONLY",
        "HINT_RUN_BASH",
        "HINT_NONE"
    ]
    for hint in priority:
        if hint in hints:
            return hint
    return hints[0]


def _get_action_sequence_text(history, n=RECENT_ACTION_N):
    actions = _get_assistant_actions(history)
    names_all = [
        _sanitize_token(item.get("name", "none"))
        for item in actions
    ]
    names = names_all[-n:]
    tokens = []
    for index, name in enumerate(names):
        tokens.append("ACTION_" + name)
        tokens.append("POS_" + str(index + 1) + "_" + name)
    for index in range(max(0, len(names) - 1)):
        tokens.append("PAIR_" + names[index] + "__" + names[index + 1])
    for index in range(max(0, len(names) - 2)):
        tokens.append(
            "TRIPLE_" + names[index] + "__" + names[index + 1]
            + "__" + names[index + 2]
        )
    for action_name in ACTION_NAMES:
        count = sum(1 for value in names_all if value == action_name)
        if count > 0:
            tokens.append(
                "COUNT_" + action_name + "_" + str(min(count, 3))
            )
    return " ".join(tokens) if tokens else "ACTION_NONE"


def _build_recent_history_text(history, n=RECENT_HISTORY_ITEMS_N):
    if not isinstance(history, list):
        return ""
    parts = []
    for item in history[-n:]:
        if not isinstance(item, dict):
            parts.append("[ITEM] " + _safe_text(item))
            continue
        role = _sanitize_token(item.get("role", "unknown"))
        parts.append("ROLE_" + role)
        content = _safe_text(item.get("content", "")).strip()
        if content:
            parts.append(content)
        name = _safe_text(item.get("name", "")).strip()
        if name:
            parts.append("ACTION_" + _sanitize_token(name))
        args = item.get("args", None)
        if args not in [None, "", {}, []]:
            parts.append("ARGS " + _safe_json_text(args))
        result = _safe_text(item.get("result_summary", "")).strip()
        if result:
            parts.append("RESULT " + result)
    return " ".join(parts)


def _make_bucket(value, kind):
    try:
        number = int(float(value))
    except Exception:
        return kind + "_unknown"

    if kind == "history":
        if number == 0: return "history_0"
        if number <= 4: return "history_1_4"
        if number <= 8: return "history_5_8"
        if number <= 12: return "history_9_12"
        return "history_13_plus"

    if kind in ["turn", "step"]:
        if number <= 1: return kind + "_0_1"
        if number <= 3: return kind + "_2_3"
        if number <= 6: return kind + "_4_6"
        if number <= 10: return kind + "_7_10"
        return kind + "_11_plus"

    if kind == "files":
        if number == 0: return "files_0"
        if number == 1: return "files_1"
        if number <= 3: return "files_2_3"
        return "files_4_plus"

    if kind == "budget":
        if number <= 1000: return "budget_0_1k"
        if number <= 3000: return "budget_1k_3k"
        if number <= 8000: return "budget_3k_8k"
        if number <= 16000: return "budget_8k_16k"
        return "budget_16k_plus"

    if kind == "elapsed":
        if number <= 60: return "elapsed_0_60"
        if number <= 300: return "elapsed_61_300"
        if number <= 900: return "elapsed_301_900"
        return "elapsed_901_plus"

    if kind == "loc":
        if number <= 1000: return "loc_0_1k"
        if number <= 10000: return "loc_1k_10k"
        if number <= 50000: return "loc_10k_50k"
        return "loc_50k_plus"

    return kind + "_unknown"


def prepare_model_input(frame):
    result = frame.copy()

    if "id" not in result.columns:
        result["id"] = ["" for _ in range(len(result))]
    if "current_prompt" not in result.columns:
        result["current_prompt"] = ""
    if "history" not in result.columns:
        result["history"] = [[] for _ in range(len(result))]
    if "session_meta" not in result.columns:
        result["session_meta"] = [{} for _ in range(len(result))]

    result["id"] = result["id"].fillna("").astype(str)
    result["current_prompt"] = result["current_prompt"].fillna("").astype(str)
    result["history"] = result["history"].apply(
        lambda value: value if isinstance(value, list) else []
    )
    result["session_meta"] = result["session_meta"].apply(
        lambda value: value if isinstance(value, dict) else {}
    )

    result["history_len"] = result["history"].apply(len)
    result["last_action"] = result["history"].apply(
        lambda value: _get_action_name_at(value, 1)
    )
    result["prev_action"] = result["history"].apply(
        lambda value: _get_action_name_at(value, 2)
    )
    result["prev2_action"] = result["history"].apply(
        lambda value: _get_action_name_at(value, 3)
    )

    result["last_action_pair"] = (
        result["prev_action"].astype(str)
        + "__" + result["last_action"].astype(str)
    )
    result["last_action_triple"] = (
        result["prev2_action"].astype(str)
        + "__" + result["prev_action"].astype(str)
        + "__" + result["last_action"].astype(str)
    )

    result["last_result_summary"] = result["history"].apply(
        lambda value: _get_action_result_at(value, 1)
    )
    result["last_result_type"] = result["last_result_summary"].apply(
        _get_result_type
    )
    result["last_success_flag"] = result["last_result_summary"].apply(
        _get_last_success_flag
    )
    result["last_args_key_signature"] = result["history"].apply(
        _get_last_args_key_signature
    )

    result["primary_prompt_hint"] = result["current_prompt"].apply(
        _get_primary_prompt_hint
    )
    result["prompt_hint_signature"] = result["current_prompt"].apply(
        lambda value: "__".join(_get_prompt_hints(value))
    )
    result["last_action_hint_cross"] = (
        result["last_action"].astype(str)
        + "__" + result["primary_prompt_hint"].astype(str)
    )

    result["user_tier"] = result["session_meta"].apply(
        lambda value: _get_meta_value(value, "user_tier", "unknown")
    )
    result["language_pref"] = result["session_meta"].apply(
        lambda value: _get_meta_value(value, "language_pref", "unknown")
    )
    result["budget_tokens_remaining"] = result["session_meta"].apply(
        lambda value: _get_meta_value(value, "budget_tokens_remaining", 0)
    )
    result["turn_index"] = result["session_meta"].apply(
        lambda value: _get_meta_value(value, "turn_index", 0)
    )
    result["elapsed_session_sec"] = result["session_meta"].apply(
        lambda value: _get_meta_value(value, "elapsed_session_sec", 0)
    )
    result["git_dirty"] = result["session_meta"].apply(
        lambda value: _get_workspace_value(value, "git_dirty", "unknown")
    )
    result["last_ci_status"] = result["session_meta"].apply(
        lambda value: _get_workspace_value(value, "last_ci_status", "unknown")
    )
    result["workspace_loc"] = result["session_meta"].apply(
        lambda value: _get_workspace_value(value, "loc", 0)
    )
    result["open_files_count"] = result["session_meta"].apply(
        lambda value: len(_get_open_files(value))
    )
    result["dominant_lang"] = result["session_meta"].apply(
        _get_dominant_lang
    )
    result["step_index"] = result["id"].apply(_extract_step_index)

    result["history_len_bucket"] = result["history_len"].apply(
        lambda value: _make_bucket(value, "history")
    )
    result["turn_index_bucket"] = result["turn_index"].apply(
        lambda value: _make_bucket(value, "turn")
    )
    result["turn_index_exact"] = result["turn_index"].apply(
        lambda value: "turn_exact_" + _sanitize_token(value)
    )
    result["step_index_bucket"] = result["step_index"].apply(
        lambda value: _make_bucket(value, "step")
    )
    result["step_index_exact"] = result["step_index"].apply(
        lambda value: "step_exact_" + _sanitize_token(value)
    )
    result["open_files_bucket"] = result["open_files_count"].apply(
        lambda value: _make_bucket(value, "files")
    )
    result["budget_bucket"] = result["budget_tokens_remaining"].apply(
        lambda value: _make_bucket(value, "budget")
    )
    result["elapsed_bucket"] = result["elapsed_session_sec"].apply(
        lambda value: _make_bucket(value, "elapsed")
    )
    result["workspace_loc_bucket"] = result["workspace_loc"].apply(
        lambda value: _make_bucket(value, "loc")
    )
    result["has_history"] = result["history_len"].apply(
        lambda value: "has_history" if value > 0 else "no_history"
    )

    result["candidate_prompt_text"] = (
        "[PROMPT] " + result["current_prompt"]
        + " [HINTS] " + result["current_prompt"].apply(
            lambda value: " ".join(_get_prompt_hints(value))
        )
    )

    result["candidate_transition_text"] = (
        "[LAST_ACTION] " + result["last_action"].astype(str)
        + " [PREV_ACTION] " + result["prev_action"].astype(str)
        + " [PRIMARY_HINT] " + result["primary_prompt_hint"].astype(str)
        + " [CROSS] " + result["last_action_hint_cross"].astype(str)
        + " [PROMPT] " + result["current_prompt"]
    )

    result["candidate_recent_user_text"] = result["history"].apply(
        lambda value: (
            "[LAST_USER] " + _get_user_text_at(value, 1)
            + " [PREV_USER] " + _get_user_text_at(value, 2)
            + " [RECENT_USERS] " + _get_recent_user_text(value)
        )
    )

    result["candidate_last_args_text"] = result["history"].apply(
        _get_last_args_text
    )

    result["candidate_last_result_text"] = (
        "[RESULT_TYPE] " + result["last_result_type"].astype(str)
        + " [RESULT] " + result["last_result_summary"].fillna("").astype(str)
    )

    result["candidate_action_sequence_text"] = result["history"].apply(
        _get_action_sequence_text
    )

    result["candidate_recent_history_text"] = result["history"].apply(
        _build_recent_history_text
    )

    result["candidate_files_text"] = result["session_meta"].apply(
        _get_open_files_text
    )

    result["candidate_semantic_text"] = (
        "current request: "
        + result["current_prompt"].str.slice(0, 1800)
        + " | recent user context: "
        + result["candidate_recent_user_text"].str.slice(0, 900)
        + " | last action: "
        + result["last_action"].astype(str)
        + " | previous action: "
        + result["prev_action"].astype(str)
        + " | last action args: "
        + result["candidate_last_args_text"].str.slice(0, 500)
        + " | last action result: "
        + result["candidate_last_result_text"].str.slice(0, 700)
        + " | open files: "
        + result["candidate_files_text"].str.slice(0, 400)
    )

    text_columns = [
        "candidate_prompt_text",
        "candidate_transition_text",
        "candidate_recent_user_text",
        "candidate_last_args_text",
        "candidate_last_result_text",
        "candidate_action_sequence_text",
        "candidate_recent_history_text",
        "candidate_files_text",
        "candidate_semantic_text"
    ]
    for column_name in text_columns:
        result[column_name] = result[column_name].fillna("").astype(str)

    for column_name in META_COLUMNS:
        result[column_name] = result[column_name].fillna("unknown").astype(str)

    return result






def _build_v4_sparse_pipeline():
    feature_transformer = ColumnTransformer(
        transformers=[
            (
                "prompt_word",
                TfidfVectorizer(
                    analyzer="word",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    max_features=55000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_prompt_text"
            ),
            (
                "prompt_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_df=0.95,
                    max_features=45000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_prompt_text"
            ),
            (
                "transition_word",
                TfidfVectorizer(
                    analyzer="word",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 3),
                    min_df=2,
                    max_df=0.98,
                    max_features=35000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_transition_text"
            ),
            (
                "recent_user_word",
                TfidfVectorizer(
                    analyzer="word",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.98,
                    max_features=20000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_recent_user_text"
            ),
            (
                "args_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_df=0.99,
                    max_features=18000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_last_args_text"
            ),
            (
                "result_word",
                TfidfVectorizer(
                    analyzer="word",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.98,
                    max_features=20000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_last_result_text"
            ),
            (
                "result_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_df=0.98,
                    max_features=10000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_last_result_text"
            ),
            (
                "action_sequence_word",
                TfidfVectorizer(
                    analyzer="word",
                    lowercase=True,
                    token_pattern=r"(?u)\b\w+\b",
                    ngram_range=(1, 3),
                    min_df=2,
                    max_df=1.0,
                    max_features=12000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_action_sequence_text"
            ),
            (
                "recent_history_word",
                TfidfVectorizer(
                    analyzer="word",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.98,
                    max_features=25000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_recent_history_text"
            ),
            (
                "recent_history_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_df=0.98,
                    max_features=15000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_recent_history_text"
            ),
            (
                "files_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(2, 5),
                    min_df=2,
                    max_df=0.99,
                    max_features=10000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_files_text"
            ),
            (
                "meta_onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    dtype=np.float32
                ),
                META_COLUMNS
            )
        ],
        transformer_weights={
            "prompt_word": 1.65,
            "prompt_char": 1.55,
            "transition_word": 1.40,
            "recent_user_word": 0.70,
            "args_char": 0.85,
            "result_word": 0.95,
            "result_char": 0.80,
            "action_sequence_word": 1.35,
            "recent_history_word": 0.55,
            "recent_history_char": 0.55,
            "files_char": 0.75,
            "meta_onehot": 1.30
        },
        sparse_threshold=1.0,
        remainder="drop"
    )

    return Pipeline([
        ("features", feature_transformer),
        (
            "clf",
            LinearSVC(
                C=1.0,
                class_weight="balanced",
                max_iter=5000
            )
        )
    ])



class EncodedTextDataset(torch.utils.data.Dataset):

    def __init__(self, encodings, labels=None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return int(
            self.encodings["input_ids"].shape[0]
        )

    def __getitem__(self, index):
        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }

        if self.labels is not None:
            item["labels"] = self.labels[index]

        return item


class V4E5FinetunedEnsembleClassifier(
    BaseEstimator,
    ClassifierMixin
):

    def __init__(
        self,
        model_name,
        revision,
        semantic_blend_weight=0.75,
        num_train_epochs=2,
        max_length=192,
        train_batch_size=8,
        inference_batch_size=32,
        gradient_accumulation_steps=6,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.06,
        max_grad_norm=1.0,
        random_state=42,
        release_after_predict=True
    ):
        self.model_name = model_name
        self.revision = revision
        self.semantic_blend_weight = (
            semantic_blend_weight
        )
        self.num_train_epochs = (
            num_train_epochs
        )
        self.max_length = max_length
        self.train_batch_size = (
            train_batch_size
        )
        self.inference_batch_size = (
            inference_batch_size
        )
        self.gradient_accumulation_steps = (
            gradient_accumulation_steps
        )
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        self.max_grad_norm = max_grad_norm
        self.random_state = random_state
        self.release_after_predict = (
            release_after_predict
        )
        self.freeze_encoder_layers = int(
            globals().get(
                "FINETUNE_FREEZE_ENCODER_LAYERS",
                8
            )
        )
        self.use_gradient_checkpointing = bool(
            globals().get(
                "FINETUNE_USE_GRADIENT_CHECKPOINTING",
                True
            )
        )


    @staticmethod
    def _row_normalize_scores(scores):
        scores = np.asarray(
            scores,
            dtype=np.float32
        )

        row_mean = scores.mean(
            axis=1,
            keepdims=True
        )

        row_std = scores.std(
            axis=1,
            keepdims=True
        )

        return (
            scores - row_mean
        ) / np.maximum(
            row_std,
            1e-6
        )


    def _align_base_scores(
        self,
        scores,
        source_classes
    ):
        source_classes = [
            str(value)
            for value in source_classes
        ]

        if source_classes == list(
            self.classes_
        ):
            return np.asarray(
                scores,
                dtype=np.float32
            )

        aligned = np.full(
            (
                len(scores),
                len(self.classes_)
            ),
            -1e6,
            dtype=np.float32
        )

        class_to_index = {
            class_name: index
            for index, class_name
            in enumerate(
                self.classes_
            )
        }

        for source_index, class_name in enumerate(
            source_classes
        ):
            aligned[
                :,
                class_to_index[class_name]
            ] = scores[
                :,
                source_index
            ]

        return aligned


    def _set_random_seed(self):
        random.seed(
            self.random_state
        )
        np.random.seed(
            self.random_state
        )
        torch.manual_seed(
            self.random_state
        )

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(
                self.random_state
            )


    def _normalize_texts(self, values):
        if isinstance(values, pd.Series):
            texts = (
                values.fillna("")
                .astype(str)
                .tolist()
            )
        elif isinstance(values, pd.DataFrame):
            texts = (
                values.iloc[:, 0]
                .fillna("")
                .astype(str)
                .tolist()
            )
        else:
            array = np.asarray(
                values,
                dtype=object
            )

            if array.ndim == 2:
                array = array[:, 0]

            texts = [
                ""
                if value is None
                else str(value)
                for value in array.tolist()
            ]

        normalized = []

        for text in texts:
            text = text.strip()

            if not text.startswith(
                "query: "
            ):
                text = (
                    "query: "
                    + text
                )

            normalized.append(
                text
            )

        return normalized


    def _initialize_label_mapping(self, y):
        self.classes_ = np.asarray(
            sorted(
                str(value)
                for value in pd.Series(
                    y
                ).astype(str).unique()
            ),
            dtype=object
        )

        self.label_to_id_ = {
            class_name: index
            for index, class_name
            in enumerate(
                self.classes_
            )
        }

        self.id_to_label_ = {
            index: class_name
            for class_name, index
            in self.label_to_id_.items()
        }


    def _encode_labels(self, y):
        return torch.tensor(
            [
                self.label_to_id_[
                    str(value)
                ]
                for value in pd.Series(
                    y
                ).astype(str).tolist()
            ],
            dtype=torch.long
        )


    def _build_class_weights(self, y):
        label_series = (
            pd.Series(y)
            .astype(str)
        )

        counts = (
            label_series.value_counts()
        )

        total_count = float(
            len(label_series)
        )

        raw_weights = []

        for class_name in self.classes_:
            class_count = float(
                counts.get(
                    class_name,
                    1.0
                )
            )

            balanced_weight = (
                total_count
                / (
                    len(self.classes_)
                    * class_count
                )
            )

            raw_weights.append(
                math.sqrt(
                    balanced_weight
                )
            )

        weights = np.asarray(
            raw_weights,
            dtype=np.float32
        )

        weights = (
            weights
            / max(
                float(
                    weights.mean()
                ),
                1e-6
            )
        )

        weights = np.clip(
            weights,
            0.60,
            2.50
        )

        self.class_weights_ = (
            weights.astype(
                np.float32
            )
        )

        return torch.tensor(
            self.class_weights_,
            dtype=torch.float32
        )


    def _load_pretrained_classifier(self):
        print(
            "E5 분류 모델 다운로드/로딩:",
            self.model_name,
            "@",
            self.revision
        )

        tokenizer = (
            AutoTokenizer
            .from_pretrained(
                self.model_name,
                revision=self.revision,
                use_fast=True
            )
        )

        model = (
            AutoModelForSequenceClassification
            .from_pretrained(
                self.model_name,
                revision=self.revision,
                num_labels=len(
                    self.classes_
                ),
                id2label=self.id_to_label_,
                label2id=self.label_to_id_,
                use_safetensors=True,
                ignore_mismatched_sizes=True
            )
        )

        return tokenizer, model


    def _configure_memory_efficient_finetuning(
        self,
        model
    ):
        base_prefix = getattr(
            model,
            "base_model_prefix",
            ""
        )
        base_model = getattr(
            model,
            base_prefix,
            None
        )

        if base_model is None:
            raise RuntimeError(
                "encoder base model을 찾지 못했습니다: "
                + str(base_prefix)
            )

        encoder = getattr(
            base_model,
            "encoder",
            None
        )
        encoder_layers = getattr(
            encoder,
            "layer",
            None
        )
        embeddings = getattr(
            base_model,
            "embeddings",
            None
        )

        if encoder_layers is None:
            raise RuntimeError(
                "encoder layer 목록을 찾지 못했습니다."
            )

        total_encoder_layers = len(
            encoder_layers
        )
        freeze_layer_count = min(
            max(
                int(self.freeze_encoder_layers),
                0
            ),
            total_encoder_layers
        )

        if embeddings is not None:
            for parameter in embeddings.parameters():
                parameter.requires_grad = False

        for layer_index, layer in enumerate(
            encoder_layers
        ):
            trainable = bool(
                layer_index
                >= freeze_layer_count
            )
            for parameter in layer.parameters():
                parameter.requires_grad = trainable

        if self.use_gradient_checkpointing:
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={
                        "use_reentrant": False
                    }
                )
            except TypeError:
                model.gradient_checkpointing_enable()

            if hasattr(model.config, "use_cache"):
                model.config.use_cache = False

        trainable_parameters = [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ]

        total_parameter_count = int(
            sum(
                parameter.numel()
                for parameter in model.parameters()
            )
        )
        trainable_parameter_count = int(
            sum(
                parameter.numel()
                for parameter in trainable_parameters
            )
        )

        if trainable_parameter_count <= 0:
            raise RuntimeError(
                "학습 가능한 parameter가 없습니다."
            )

        self.total_parameter_count_ = (
            total_parameter_count
        )
        self.trainable_parameter_count_ = (
            trainable_parameter_count
        )
        self.total_encoder_layers_ = int(
            total_encoder_layers
        )
        self.frozen_encoder_layers_ = int(
            freeze_layer_count
        )

        print(
            "부분 파인튜닝 설정:",
            "encoder",
            total_encoder_layers,
            "개 중 하위",
            freeze_layer_count,
            "개 고정 | trainable",
            f"{trainable_parameter_count:,}",
            "/",
            f"{total_parameter_count:,}",
            "| gradient checkpointing",
            self.use_gradient_checkpointing
        )

        return trainable_parameters


    def _tokenize_training_texts(
        self,
        tokenizer,
        texts
    ):
        return tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )


    def _capture_finetuned_model(
        self,
        tokenizer,
        model
    ):
        capture_dir = Path(
            tempfile.mkdtemp(
                prefix="e5_finetuned_capture_"
            )
        )

        try:
            model = model.to(
                "cpu"
            )

            model.half()
            model.eval()

            tokenizer.save_pretrained(
                capture_dir
            )

            model.save_pretrained(
                capture_dir,
                safe_serialization=True
            )

            model_files = {}

            for file_path in (
                capture_dir.iterdir()
            ):
                if file_path.is_file():
                    model_files[
                        file_path.name
                    ] = file_path.read_bytes()

            required_files = {
                "config.json",
                "model.safetensors"
            }

            missing_files = (
                required_files
                - set(
                    model_files.keys()
                )
            )

            if len(missing_files) > 0:
                raise RuntimeError(
                    "파인튜닝 모델 캡처 누락: "
                    + str(
                        sorted(
                            missing_files
                        )
                    )
                )

            self.finetuned_model_files_ = (
                model_files
            )

        finally:
            shutil.rmtree(
                capture_dir,
                ignore_errors=True
            )


    def _write_finetuned_model_files(self):
        runtime_dir = Path(
            tempfile.mkdtemp(
                prefix="e5_finetuned_runtime_"
            )
        )

        for file_name, file_bytes in (
            self.finetuned_model_files_.items()
        ):
            (
                runtime_dir
                / file_name
            ).write_bytes(
                file_bytes
            )

        return runtime_dir


    def _build_runtime_classifier(self):
        if getattr(
            self,
            "_runtime_model",
            None
        ) is not None:
            return

        runtime_dir = (
            self._write_finetuned_model_files()
        )

        tokenizer = (
            AutoTokenizer
            .from_pretrained(
                runtime_dir,
                local_files_only=True,
                use_fast=True
            )
        )

        model = (
            AutoModelForSequenceClassification
            .from_pretrained(
                runtime_dir,
                local_files_only=True,
                use_safetensors=True
            )
        )

        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        model.to(
            device
        )

        if device.type == "cuda":
            model.half()
        else:
            model.float()

        model.eval()

        self._runtime_model = model
        self._runtime_tokenizer = (
            tokenizer
        )
        self._runtime_device = device
        self._runtime_temp_dir = (
            runtime_dir
        )


    def _release_runtime_classifier(self):
        self._runtime_model = None
        self._runtime_tokenizer = None
        self._runtime_device = None

        runtime_temp_dir = getattr(
            self,
            "_runtime_temp_dir",
            None
        )

        if runtime_temp_dir is not None:
            shutil.rmtree(
                runtime_temp_dir,
                ignore_errors=True
            )

        self._runtime_temp_dir = None

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


    def _predict_logits_with_model(
        self,
        model,
        tokenizer,
        device,
        texts,
        batch_size=None
    ):
        if batch_size is None:
            batch_size = (
                self.inference_batch_size
            )

        normalized_texts = (
            self._normalize_texts(
                texts
            )
        )

        logits_batches = []

        model.eval()

        predict_start_time = (
            time.time()
        )

        with torch.inference_mode():

            for start_index in range(
                0,
                len(normalized_texts),
                batch_size
            ):
                batch_texts = (
                    normalized_texts[
                        start_index:
                        start_index
                        + batch_size
                    ]
                )

                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt"
                )

                encoded = {
                    key: value.to(
                        device,
                        non_blocking=True
                    )
                    for key, value
                    in encoded.items()
                }

                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=(
                        device.type
                        == "cuda"
                    )
                ):
                    logits = model(
                        **encoded
                    ).logits

                logits_batches.append(
                    logits.float()
                    .cpu()
                    .numpy()
                )

        if len(logits_batches) == 0:
            logits_array = np.zeros(
                (
                    0,
                    len(
                        self.classes_
                    )
                ),
                dtype=np.float32
            )
        else:
            logits_array = np.vstack(
                logits_batches
            ).astype(
                np.float32,
                copy=False
            )

        elapsed_sec = (
            time.time()
            - predict_start_time
        )

        print(
            "파인튜닝 E5 추론 완료:",
            len(normalized_texts),
            "건 |",
            round(
                elapsed_sec,
                2
            ),
            "초 |",
            round(
                len(normalized_texts)
                / max(
                    elapsed_sec,
                    1e-9
                ),
                2
            ),
            "rows/sec"
        )

        return logits_array


    def _train_transformer(
        self,
        train_texts,
        train_y,
        num_epochs,
        valid_texts=None,
        valid_y=None,
        base_valid_scores=None,
        blend_candidates=None
    ):
        self._set_random_seed()

        tokenizer, model = (
            self._load_pretrained_classifier()
        )

        trainable_parameters = (
            self._configure_memory_efficient_finetuning(
                model
            )
        )

        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        if device.type != "cuda":
            raise RuntimeError(
                "CUDA GPU가 필요합니다."
            )

        normalized_train_texts = (
            self._normalize_texts(
                train_texts
            )
        )

        train_encodings = (
            self._tokenize_training_texts(
                tokenizer,
                normalized_train_texts
            )
        )

        train_label_tensor = (
            self._encode_labels(
                train_y
            )
        )

        train_dataset = (
            EncodedTextDataset(
                train_encodings,
                train_label_tensor
            )
        )

        train_loader = (
            torch.utils.data.DataLoader(
                train_dataset,
                batch_size=(
                    self.train_batch_size
                ),
                shuffle=True,
                num_workers=0,
                pin_memory=True
            )
        )

        class_weights = (
            self._build_class_weights(
                train_y
            )
            .to(
                device
            )
        )

        model.to(
            device
        )

        optimizer = (
            torch.optim.AdamW(
                trainable_parameters,
                lr=self.learning_rate,
                weight_decay=(
                    self.weight_decay
                )
            )
        )

        update_steps_per_epoch = int(
            math.ceil(
                len(train_loader)
                / max(
                    self.gradient_accumulation_steps,
                    1
                )
            )
        )

        total_update_steps = (
            update_steps_per_epoch
            * int(
                num_epochs
            )
        )

        warmup_steps = int(
            total_update_steps
            * self.warmup_ratio
        )

        scheduler = (
            get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=(
                    warmup_steps
                ),
                num_training_steps=(
                    total_update_steps
                )
            )
        )

        scaler = (
            torch.cuda.amp.GradScaler(
                enabled=True
            )
        )

        best_state_dir = Path(
            tempfile.mkdtemp(
                prefix="e5_best_state_"
            )
        )

        best_state_path = (
            best_state_dir
            / "best_state.pt"
        )

        best_record = None
        validation_rows = []
        best_valid_logits = None

        try:
            for epoch_index in range(
                int(
                    num_epochs
                )
            ):
                epoch_number = (
                    epoch_index + 1
                )

                model.train()

                optimizer.zero_grad(
                    set_to_none=True
                )

                epoch_loss_sum = 0.0
                epoch_item_count = 0
                epoch_start_time = (
                    time.time()
                )

                for step_index, batch in enumerate(
                    train_loader
                ):
                    labels = (
                        batch.pop(
                            "labels"
                        )
                        .to(
                            device,
                            non_blocking=True
                        )
                    )

                    batch = {
                        key: value.to(
                            device,
                            non_blocking=True
                        )
                        for key, value
                        in batch.items()
                    }

                    with torch.autocast(
                        device_type="cuda",
                        dtype=torch.float16,
                        enabled=True
                    ):
                        logits = model(
                            **batch
                        ).logits

                        loss = (
                            torch.nn.functional
                            .cross_entropy(
                                logits,
                                labels,
                                weight=(
                                    class_weights
                                )
                            )
                        )

                        scaled_loss = (
                            loss
                            / max(
                                self.gradient_accumulation_steps,
                                1
                            )
                        )

                    scaler.scale(
                        scaled_loss
                    ).backward()

                    should_update = (
                        (
                            step_index + 1
                        )
                        % max(
                            self.gradient_accumulation_steps,
                            1
                        )
                        == 0
                        or (
                            step_index + 1
                            == len(
                                train_loader
                            )
                        )
                    )

                    if should_update:
                        scaler.unscale_(
                            optimizer
                        )

                        torch.nn.utils.clip_grad_norm_(
                            trainable_parameters,
                            self.max_grad_norm
                        )

                        scaler.step(
                            optimizer
                        )

                        scaler.update()

                        scheduler.step()

                        optimizer.zero_grad(
                            set_to_none=True
                        )

                    batch_size_now = int(
                        labels.shape[0]
                    )

                    epoch_loss_sum += (
                        float(
                            loss.detach()
                            .cpu()
                            .item()
                        )
                        * batch_size_now
                    )

                    epoch_item_count += (
                        batch_size_now
                    )

                epoch_loss = (
                    epoch_loss_sum
                    / max(
                        epoch_item_count,
                        1
                    )
                )

                epoch_elapsed_sec = (
                    time.time()
                    - epoch_start_time
                )

                print(
                    "epoch",
                    epoch_number,
                    "/",
                    num_epochs,
                    "| train loss =",
                    round(
                        epoch_loss,
                        6
                    ),
                    "| elapsed =",
                    round(
                        epoch_elapsed_sec,
                        2
                    ),
                    "초"
                )

                if valid_texts is None:
                    continue

                valid_logits = (
                    self._predict_logits_with_model(
                        model=model,
                        tokenizer=tokenizer,
                        device=device,
                        texts=valid_texts,
                        batch_size=(
                            self.inference_batch_size
                        )
                    )
                )

                normalized_semantic_scores = (
                    self._row_normalize_scores(
                        valid_logits
                    )
                )

                valid_y_array = np.asarray(
                    pd.Series(
                        valid_y
                    ).astype(str)
                )

                semantic_predictions = (
                    self.classes_[
                        np.argmax(
                            normalized_semantic_scores,
                            axis=1
                        )
                    ]
                )

                semantic_only_f1 = f1_score(
                    valid_y_array,
                    semantic_predictions,
                    average="macro"
                )

                semantic_only_accuracy = (
                    accuracy_score(
                        valid_y_array,
                        semantic_predictions
                    )
                )

                epoch_records = []

                for blend_weight in (
                    blend_candidates
                ):
                    combined_scores = (
                        base_valid_scores
                        + float(
                            blend_weight
                        )
                        * normalized_semantic_scores
                    )

                    blend_predictions = (
                        self.classes_[
                            np.argmax(
                                combined_scores,
                                axis=1
                            )
                        ]
                    )

                    blend_macro_f1 = (
                        f1_score(
                            valid_y_array,
                            blend_predictions,
                            average="macro"
                        )
                    )

                    blend_accuracy = (
                        accuracy_score(
                            valid_y_array,
                            blend_predictions
                        )
                    )

                    record = {
                        "epoch": (
                            epoch_number
                        ),
                        "semantic_blend_weight": (
                            float(
                                blend_weight
                            )
                        ),
                        "macro_f1": (
                            float(
                                blend_macro_f1
                            )
                        ),
                        "accuracy": (
                            float(
                                blend_accuracy
                            )
                        ),
                        "semantic_only_f1": (
                            float(
                                semantic_only_f1
                            )
                        ),
                        "semantic_only_accuracy": (
                            float(
                                semantic_only_accuracy
                            )
                        ),
                        "train_loss": (
                            float(
                                epoch_loss
                            )
                        ),
                        "epoch_elapsed_sec": (
                            float(
                                epoch_elapsed_sec
                            )
                        )
                    }

                    epoch_records.append(
                        record
                    )

                validation_rows.extend(
                    epoch_records
                )

                epoch_best_record = max(
                    epoch_records,
                    key=lambda row: (
                        row["macro_f1"],
                        row["accuracy"]
                    )
                )

                is_better_epoch = (
                    best_record is None
                    or (
                        epoch_best_record[
                            "macro_f1"
                        ],
                        epoch_best_record[
                            "accuracy"
                        ]
                    )
                    > (
                        best_record[
                            "macro_f1"
                        ],
                        best_record[
                            "accuracy"
                        ]
                    )
                )

                if is_better_epoch:
                    best_record = (
                        epoch_best_record.copy()
                    )

                    torch.save(
                        model.state_dict(),
                        best_state_path
                    )

                    best_valid_logits = (
                        valid_logits.copy()
                    )

                print(
                    "epoch",
                    epoch_number,
                    "최고 앙상블 F1:",
                    round(
                        max(
                            row["macro_f1"]
                            for row in validation_rows
                            if row["epoch"]
                            == epoch_number
                        ),
                        6
                    )
                )

            if valid_texts is not None:
                if best_record is None:
                    raise RuntimeError(
                        "검증 최고 모델을 선택하지 못했습니다."
                    )

                best_state = torch.load(
                    best_state_path,
                    map_location=device,
                    weights_only=True
                )

                model.load_state_dict(
                    best_state,
                    strict=True
                )

                self.selected_num_epochs_ = int(
                    best_record[
                        "epoch"
                    ]
                )

                self.semantic_blend_weight = float(
                    best_record[
                        "semantic_blend_weight"
                    ]
                )

                self.validation_history_ = (
                    pd.DataFrame(
                        validation_rows
                    )
                    .sort_values(
                        [
                            "macro_f1",
                            "accuracy"
                        ],
                        ascending=False
                    )
                    .reset_index(
                        drop=True
                    )
                )

                self.validation_best_record_ = (
                    best_record
                )

                self.validation_semantic_scores_ = (
                    self._row_normalize_scores(
                        best_valid_logits
                    )
                )

            else:
                self.selected_num_epochs_ = int(
                    num_epochs
                )

            self._capture_finetuned_model(
                tokenizer,
                model
            )

        finally:
            shutil.rmtree(
                best_state_dir,
                ignore_errors=True
            )

            del model
            del tokenizer
            del train_encodings
            del train_dataset
            del train_loader

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()


    def fit_with_validation(
        self,
        train_frame,
        train_y,
        valid_frame,
        valid_y,
        blend_candidates
    ):
        fit_start_time = (
            time.time()
        )

        self._initialize_label_mapping(
            train_y
        )

        print("=" * 80)
        print("v4 sparse base 모델 학습")
        print("=" * 80)

        self.base_model_ = (
            _build_v4_sparse_pipeline()
        )

        self.base_model_.fit(
            train_frame,
            train_y
        )

        base_valid_scores = (
            self.base_model_
            .decision_function(
                valid_frame
            )
        )

        base_valid_scores = (
            self._align_base_scores(
                base_valid_scores,
                self.base_model_.classes_
            )
        )

        base_valid_scores = (
            self._row_normalize_scores(
                base_valid_scores
            )
        )

        print("=" * 80)
        print("multilingual-E5 직접 파인튜닝")
        print("=" * 80)

        self._train_transformer(
            train_texts=train_frame[
                "candidate_semantic_text"
            ],
            train_y=train_y,
            num_epochs=(
                self.num_train_epochs
            ),
            valid_texts=valid_frame[
                "candidate_semantic_text"
            ],
            valid_y=valid_y,
            base_valid_scores=(
                base_valid_scores
            ),
            blend_candidates=(
                blend_candidates
            )
        )

        self.validation_base_scores_ = (
            base_valid_scores
        )

        print(
            "v6 validation 학습 완료:",
            round(
                time.time()
                - fit_start_time,
                2
            ),
            "초"
        )

        return self


    def fit(self, frame, y):
        fit_start_time = (
            time.time()
        )

        self._initialize_label_mapping(
            y
        )

        print("=" * 80)
        print("v4 sparse base 모델 전체 학습")
        print("=" * 80)

        self.base_model_ = (
            _build_v4_sparse_pipeline()
        )

        self.base_model_.fit(
            frame,
            y
        )

        print("=" * 80)
        print(
            "multilingual-E5 전체 데이터 파인튜닝:",
            self.num_train_epochs,
            "epoch"
        )
        print("=" * 80)

        self._train_transformer(
            train_texts=frame[
                "candidate_semantic_text"
            ],
            train_y=y,
            num_epochs=(
                self.num_train_epochs
            )
        )

        print(
            "v6 ensemble 전체 학습 완료:",
            round(
                time.time()
                - fit_start_time,
                2
            ),
            "초"
        )

        return self


    def _predict_finetuned_scores(
        self,
        frame
    ):
        self._build_runtime_classifier()

        scores = (
            self._predict_logits_with_model(
                model=self._runtime_model,
                tokenizer=(
                    self._runtime_tokenizer
                ),
                device=(
                    self._runtime_device
                ),
                texts=frame[
                    "candidate_semantic_text"
                ],
                batch_size=(
                    self.inference_batch_size
                )
            )
        )

        if self.release_after_predict:
            self._release_runtime_classifier()

        return self._row_normalize_scores(
            scores
        )


    def decision_function_components(
        self,
        frame
    ):
        base_scores = (
            self.base_model_
            .decision_function(
                frame
            )
        )

        base_scores = (
            self._align_base_scores(
                base_scores,
                self.base_model_.classes_
            )
        )

        finetuned_scores = (
            self._predict_finetuned_scores(
                frame
            )
        )

        return (
            self._row_normalize_scores(
                base_scores
            ),
            finetuned_scores
        )


    def predict_from_components(
        self,
        base_scores,
        finetuned_scores,
        semantic_blend_weight=None
    ):
        if semantic_blend_weight is None:
            semantic_blend_weight = (
                self.semantic_blend_weight
            )

        combined_scores = (
            base_scores
            + float(
                semantic_blend_weight
            )
            * finetuned_scores
        )

        return self.classes_[
            np.argmax(
                combined_scores,
                axis=1
            )
        ]


    def predict_base(self, frame):
        return self.base_model_.predict(
            frame
        )


    def predict_finetuned(self, frame):
        finetuned_scores = (
            self._predict_finetuned_scores(
                frame
            )
        )

        return self.classes_[
            np.argmax(
                finetuned_scores,
                axis=1
            )
        ]


    def predict(self, frame):
        (
            base_scores,
            finetuned_scores
        ) = self.decision_function_components(
            frame
        )

        return self.predict_from_components(
            base_scores,
            finetuned_scores,
            self.semantic_blend_weight
        )


    def __getstate__(self):
        state = self.__dict__.copy()

        state["_runtime_model"] = None
        state["_runtime_tokenizer"] = None
        state["_runtime_device"] = None
        state["_runtime_temp_dir"] = None

        return state


class V7TransitionRuleEnsembleClassifier(
    V4E5FinetunedEnsembleClassifier
):

    def __init__(
        self,
        model_name,
        revision,
        semantic_blend_weight=0.75,
        transition_blend_weight=0.30,
        rule_blend_weight=0.10,
        transition_alpha=12.0,
        transition_component_weights=None,
        num_train_epochs=2,
        max_length=192,
        train_batch_size=8,
        inference_batch_size=32,
        gradient_accumulation_steps=6,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.06,
        max_grad_norm=1.0,
        random_state=42,
        release_after_predict=True
    ):
        super().__init__(
            model_name=model_name,
            revision=revision,
            semantic_blend_weight=(
                semantic_blend_weight
            ),
            num_train_epochs=(
                num_train_epochs
            ),
            max_length=max_length,
            train_batch_size=(
                train_batch_size
            ),
            inference_batch_size=(
                inference_batch_size
            ),
            gradient_accumulation_steps=(
                gradient_accumulation_steps
            ),
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            warmup_ratio=warmup_ratio,
            max_grad_norm=max_grad_norm,
            random_state=random_state,
            release_after_predict=(
                release_after_predict
            )
        )

        self.transition_blend_weight = float(
            transition_blend_weight
        )
        self.rule_blend_weight = float(
            rule_blend_weight
        )
        self.transition_alpha = float(
            transition_alpha
        )

        if transition_component_weights is None:
            transition_component_weights = {
                "last_action": 1.00,
                "last_action_pair": 1.15,
                "action_hint": 0.95,
                "last_result_type": 0.55,
                "action_result": 0.75,
                "step_hint": 0.45
            }

        self.transition_component_weights = dict(
            transition_component_weights
        )


    @staticmethod
    def _make_group_key(row, columns):
        return tuple(
            str(
                row.get(
                    column_name,
                    "unknown"
                )
            )
            for column_name in columns
        )


    def _get_transition_specs(self):
        return {
            "last_action": [
                "last_action"
            ],
            "last_action_pair": [
                "last_action_pair"
            ],
            "action_hint": [
                "last_action",
                "primary_prompt_hint"
            ],
            "last_result_type": [
                "last_result_type"
            ],
            "action_result": [
                "last_action",
                "last_result_type"
            ],
            "step_hint": [
                "step_index_bucket",
                "primary_prompt_hint"
            ]
        }


    def _fit_transition_tables(
        self,
        frame,
        y
    ):
        train_frame = frame.reset_index(
            drop=True
        ).copy()

        labels = (
            pd.Series(y)
            .reset_index(drop=True)
            .astype(str)
        )

        if len(train_frame) != len(labels):
            raise ValueError(
                "transition 학습 행 수 불일치"
            )

        class_to_index = {
            class_name: index
            for index, class_name
            in enumerate(
                self.classes_
            )
        }

        global_counts = np.zeros(
            len(self.classes_),
            dtype=np.float64
        )

        for label in labels:
            global_counts[
                class_to_index[label]
            ] += 1.0

        global_probs = (
            global_counts + 1.0
        ) / (
            global_counts.sum()
            + len(self.classes_)
        )

        self.transition_global_probs_ = (
            global_probs.astype(
                np.float32
            )
        )

        self.transition_tables_ = {}
        self.transition_specs_ = (
            self._get_transition_specs()
        )

        for spec_name, columns in (
            self.transition_specs_.items()
        ):
            grouped_counts = {}

            for row_index, (_, row) in enumerate(
                train_frame.iterrows()
            ):
                key = self._make_group_key(
                    row,
                    columns
                )

                if key not in grouped_counts:
                    grouped_counts[key] = np.zeros(
                        len(self.classes_),
                        dtype=np.float64
                    )

                label = labels.iloc[
                    row_index
                ]

                grouped_counts[key][
                    class_to_index[label]
                ] += 1.0

            table = {}

            for key, counts in (
                grouped_counts.items()
            ):
                group_total = float(
                    counts.sum()
                )

                smoothed_probs = (
                    counts
                    + self.transition_alpha
                    * global_probs
                ) / (
                    group_total
                    + self.transition_alpha
                )

                log_ratio = np.log(
                    np.maximum(
                        smoothed_probs,
                        1e-9
                    )
                ) - np.log(
                    np.maximum(
                        global_probs,
                        1e-9
                    )
                )

                table[key] = np.clip(
                    log_ratio,
                    -3.0,
                    3.0
                ).astype(
                    np.float32
                )

            self.transition_tables_[
                spec_name
            ] = table

        return self


    def _predict_transition_scores(
        self,
        frame
    ):
        scores = np.zeros(
            (
                len(frame),
                len(self.classes_)
            ),
            dtype=np.float32
        )

        if len(frame) == 0:
            return scores

        for spec_name, columns in (
            self.transition_specs_.items()
        ):
            table = self.transition_tables_[
                spec_name
            ]

            component_weight = float(
                self.transition_component_weights
                .get(
                    spec_name,
                    1.0
                )
            )

            for row_position, (_, row) in enumerate(
                frame.iterrows()
            ):
                key = self._make_group_key(
                    row,
                    columns
                )

                value = table.get(
                    key
                )

                if value is not None:
                    scores[
                        row_position
                    ] += (
                        component_weight
                        * value
                    )

        return self._row_normalize_scores(
            scores
        )


    def _build_rule_scores(
        self,
        frame
    ):
        scores = np.zeros(
            (
                len(frame),
                len(self.classes_)
            ),
            dtype=np.float32
        )

        class_to_index = {
            class_name: index
            for index, class_name
            in enumerate(
                self.classes_
            )
        }

        hint_to_action = {
            "HINT_READ_FILE": "read_file",
            "HINT_GREP_SEARCH": "grep_search",
            "HINT_GLOB_PATTERN": "glob_pattern",
            "HINT_LIST_DIRECTORY": "list_directory",
            "HINT_EDIT_FILE": "edit_file",
            "HINT_APPLY_PATCH": "apply_patch",
            "HINT_WRITE_FILE": "write_file",
            "HINT_RUN_TESTS": "run_tests",
            "HINT_LINT_TYPE": "lint_or_typecheck",
            "HINT_RUN_BASH": "run_bash",
            "HINT_WEB_SEARCH": "web_search",
            "HINT_ASK_USER": "ask_user",
            "HINT_PLAN_TASK": "plan_task",
            "HINT_RESPOND_ONLY": "respond_only"
        }

        editing_actions = {
            "edit_file",
            "apply_patch",
            "write_file"
        }

        for row_position, (_, row) in enumerate(
            frame.iterrows()
        ):
            primary_hint = str(
                row.get(
                    "primary_prompt_hint",
                    "HINT_NONE"
                )
            )

            hint_signature = str(
                row.get(
                    "prompt_hint_signature",
                    "HINT_NONE"
                )
            )

            all_hints = [
                hint
                for hint in hint_signature.split(
                    "__"
                )
                if hint in hint_to_action
            ]

            primary_action = hint_to_action.get(
                primary_hint
            )

            if primary_action in class_to_index:
                scores[
                    row_position,
                    class_to_index[primary_action]
                ] += 1.00

            for hint in all_hints:
                action_name = hint_to_action[
                    hint
                ]

                if action_name in class_to_index:
                    scores[
                        row_position,
                        class_to_index[action_name]
                    ] += 0.20

            last_action = str(
                row.get(
                    "last_action",
                    "none"
                )
            )

            result_type = str(
                row.get(
                    "last_result_type",
                    "result_none"
                )
            )

            prompt_text = str(
                row.get(
                    "current_prompt",
                    ""
                )
            ).lower()

            if last_action in editing_actions:
                if primary_hint == "HINT_RUN_TESTS":
                    scores[
                        row_position,
                        class_to_index[
                            "run_tests"
                        ]
                    ] += 0.70

                if primary_hint == "HINT_LINT_TYPE":
                    scores[
                        row_position,
                        class_to_index[
                            "lint_or_typecheck"
                        ]
                    ] += 0.70

            if (
                result_type
                in {
                    "result_test_fail",
                    "result_error"
                }
                and re.search(
                    r"\b(fix|change|modify|patch|correct)\b|"
                    r"고쳐|수정|바꿔|패치",
                    prompt_text
                )
            ):
                scores[
                    row_position,
                    class_to_index[
                        "edit_file"
                    ]
                ] += 0.35

                scores[
                    row_position,
                    class_to_index[
                        "apply_patch"
                    ]
                ] += 0.20

            if (
                primary_hint == "HINT_GREP_SEARCH"
                and re.search(
                    r"\b(where|usage|usages|reference|references|"
                    r"occurrence|called|used)\b|"
                    r"어디서|사용되는|참조|호출|등장",
                    prompt_text
                )
            ):
                scores[
                    row_position,
                    class_to_index[
                        "grep_search"
                    ]
                ] += 0.45

            if (
                primary_hint == "HINT_LIST_DIRECTORY"
                and re.search(
                    r"\b(folder|directory|tree|entries|inside)\b|"
                    r"폴더|디렉토리|안에 뭐|목록|트리",
                    prompt_text
                )
            ):
                scores[
                    row_position,
                    class_to_index[
                        "list_directory"
                    ]
                ] += 0.45

            if (
                primary_hint == "HINT_GLOB_PATTERN"
                and re.search(
                    r"\*\.|\b(extension|filename|pattern|all files)\b|"
                    r"확장자|파일명|패턴|모든 .+ 파일",
                    prompt_text
                )
            ):
                scores[
                    row_position,
                    class_to_index[
                        "glob_pattern"
                    ]
                ] += 0.45

        return self._row_normalize_scores(
            scores
        )


    def fit_with_validation(
        self,
        train_frame,
        train_y,
        valid_frame,
        valid_y,
        blend_candidates,
        transition_blend_candidates,
        rule_blend_candidates
    ):
        super().fit_with_validation(
            train_frame=train_frame,
            train_y=train_y,
            valid_frame=valid_frame,
            valid_y=valid_y,
            blend_candidates=blend_candidates
        )

        self._fit_transition_tables(
            train_frame,
            train_y
        )

        transition_scores = (
            self._predict_transition_scores(
                valid_frame
            )
        )

        rule_scores = (
            self._build_rule_scores(
                valid_frame
            )
        )

        v6_control_scores = (
            self.validation_base_scores_
            + float(
                self.semantic_blend_weight
            )
            * self.validation_semantic_scores_
        )

        valid_y_array = np.asarray(
            pd.Series(valid_y)
            .astype(str)
        )

        v6_control_predictions = (
            self.classes_[
                np.argmax(
                    v6_control_scores,
                    axis=1
                )
            ]
        )

        self.validation_v6_control_f1_ = (
            f1_score(
                valid_y_array,
                v6_control_predictions,
                average="macro"
            )
        )

        self.validation_v6_control_accuracy_ = (
            accuracy_score(
                valid_y_array,
                v6_control_predictions
            )
        )

        search_rows = []
        best_record = None
        best_predictions = None

        for transition_weight in (
            transition_blend_candidates
        ):
            for rule_weight in (
                rule_blend_candidates
            ):
                combined_scores = (
                    v6_control_scores
                    + float(
                        transition_weight
                    )
                    * transition_scores
                    + float(
                        rule_weight
                    )
                    * rule_scores
                )

                predictions = (
                    self.classes_[
                        np.argmax(
                            combined_scores,
                            axis=1
                        )
                    ]
                )

                macro_f1 = f1_score(
                    valid_y_array,
                    predictions,
                    average="macro"
                )

                accuracy = accuracy_score(
                    valid_y_array,
                    predictions
                )

                record = {
                    "transition_blend_weight": (
                        float(
                            transition_weight
                        )
                    ),
                    "rule_blend_weight": (
                        float(
                            rule_weight
                        )
                    ),
                    "macro_f1": float(
                        macro_f1
                    ),
                    "accuracy": float(
                        accuracy
                    )
                }

                search_rows.append(
                    record
                )

                record_key = (
                    record["macro_f1"],
                    record["accuracy"],
                    -(
                        record[
                            "transition_blend_weight"
                        ]
                        + record[
                            "rule_blend_weight"
                        ]
                    )
                )

                if (
                    best_record is None
                    or record_key
                    > (
                        best_record["macro_f1"],
                        best_record["accuracy"],
                        -(
                            best_record[
                                "transition_blend_weight"
                            ]
                            + best_record[
                                "rule_blend_weight"
                            ]
                        )
                    )
                ):
                    best_record = record.copy()
                    best_predictions = (
                        predictions.copy()
                    )

        self.transition_blend_weight = float(
            best_record[
                "transition_blend_weight"
            ]
        )

        self.rule_blend_weight = float(
            best_record[
                "rule_blend_weight"
            ]
        )

        self.validation_transition_scores_ = (
            transition_scores
        )
        self.validation_rule_scores_ = (
            rule_scores
        )
        self.validation_v6_control_scores_ = (
            v6_control_scores
        )
        self.validation_v6_control_predictions_ = (
            v6_control_predictions
        )
        self.validation_transition_rule_history_ = (
            pd.DataFrame(
                search_rows
            )
            .sort_values(
                [
                    "macro_f1",
                    "accuracy",
                    "transition_blend_weight",
                    "rule_blend_weight"
                ],
                ascending=[
                    False,
                    False,
                    True,
                    True
                ]
            )
            .reset_index(
                drop=True
            )
        )
        self.validation_best_predictions_ = (
            best_predictions
        )

        return self


    def fit(self, frame, y):
        super().fit(
            frame,
            y
        )

        self._fit_transition_tables(
            frame,
            y
        )

        return self


    def decision_function_components(
        self,
        frame
    ):
        (
            base_scores,
            finetuned_scores
        ) = super().decision_function_components(
            frame
        )

        transition_scores = (
            self._predict_transition_scores(
                frame
            )
        )

        rule_scores = (
            self._build_rule_scores(
                frame
            )
        )

        return (
            base_scores,
            finetuned_scores,
            transition_scores,
            rule_scores
        )


    def predict_from_all_components(
        self,
        base_scores,
        finetuned_scores,
        transition_scores,
        rule_scores,
        semantic_blend_weight=None,
        transition_blend_weight=None,
        rule_blend_weight=None
    ):
        if semantic_blend_weight is None:
            semantic_blend_weight = (
                self.semantic_blend_weight
            )

        if transition_blend_weight is None:
            transition_blend_weight = (
                self.transition_blend_weight
            )

        if rule_blend_weight is None:
            rule_blend_weight = (
                self.rule_blend_weight
            )

        combined_scores = (
            base_scores
            + float(
                semantic_blend_weight
            )
            * finetuned_scores
            + float(
                transition_blend_weight
            )
            * transition_scores
            + float(
                rule_blend_weight
            )
            * rule_scores
        )

        return self.classes_[
            np.argmax(
                combined_scores,
                axis=1
            )
        ]


    def predict(self, frame):
        (
            base_scores,
            finetuned_scores,
            transition_scores,
            rule_scores
        ) = self.decision_function_components(
            frame
        )

        return self.predict_from_all_components(
            base_scores,
            finetuned_scores,
            transition_scores,
            rule_scores
        )


class V8TemplateMemoryEnsembleClassifier(
    V7TransitionRuleEnsembleClassifier
):

    def __init__(
        self,
        model_name,
        revision,
        semantic_blend_weight=0.75,
        transition_blend_weight=0.30,
        rule_blend_weight=0.00,
        template_mode="off",
        template_blend_weight=0.00,
        template_min_support=5,
        template_min_purity=0.90,
        template_override_margin=None,
        template_table_min_support=2,
        transition_alpha=12.0,
        transition_component_weights=None,
        num_train_epochs=2,
        max_length=192,
        train_batch_size=8,
        inference_batch_size=32,
        gradient_accumulation_steps=6,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.06,
        max_grad_norm=1.0,
        random_state=42,
        release_after_predict=True
    ):
        super().__init__(
            model_name=model_name,
            revision=revision,
            semantic_blend_weight=semantic_blend_weight,
            transition_blend_weight=transition_blend_weight,
            rule_blend_weight=rule_blend_weight,
            transition_alpha=transition_alpha,
            transition_component_weights=(
                transition_component_weights
            ),
            num_train_epochs=num_train_epochs,
            max_length=max_length,
            train_batch_size=train_batch_size,
            inference_batch_size=inference_batch_size,
            gradient_accumulation_steps=(
                gradient_accumulation_steps
            ),
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            warmup_ratio=warmup_ratio,
            max_grad_norm=max_grad_norm,
            random_state=random_state,
            release_after_predict=release_after_predict
        )

        self.template_mode = str(template_mode)
        self.template_blend_weight = float(
            template_blend_weight
        )
        self.template_min_support = int(
            template_min_support
        )
        self.template_min_purity = float(
            template_min_purity
        )
        self.template_override_margin = (
            None
            if template_override_margin is None
            else float(template_override_margin)
        )
        self.template_table_min_support = int(
            template_table_min_support
        )


    @staticmethod
    def _normalize_prompt_template(
        value,
        aggressive=False
    ):
        text = "" if value is None else str(value)
        text = unicodedata.normalize(
            "NFKC",
            text
        )

        text = re.sub(
            r"```[\s\S]*?```",
            " __code__ ",
            text
        )
        text = re.sub(
            r"https?://\S+|www\.\S+",
            " __url__ ",
            text,
            flags=re.IGNORECASE
        )
        text = re.sub(
            r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b",
            " __email__ ",
            text
        )
        text = re.sub(
            r"(?:[A-Za-z]:\\|/)(?:[^\s'\"<>|]+[/\\])*[^\s'\"<>|]*",
            " __path__ ",
            text
        )
        text = re.sub(
            r"\b[^\s/\\]+\.(?:py|js|jsx|ts|tsx|java|kt|kts|c|cc|cpp|h|hpp|cs|go|rs|rb|php|html|css|scss|json|jsonl|yaml|yml|toml|xml|md|txt|csv|sql|ipynb|sh|bat|ps1)\b",
            " __file__ ",
            text,
            flags=re.IGNORECASE
        )
        text = re.sub(
            r"(['\"])(?:\\.|(?!\1).)*\1",
            " __str__ ",
            text
        )
        text = re.sub(
            r"\b[0-9a-fA-F]{8,}\b|\b[0-9a-fA-F]{8}-[0-9a-fA-F-]{20,}\b",
            " __hash__ ",
            text
        )
        text = re.sub(
            r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b",
            " __id__ ",
            text
        )
        text = re.sub(
            r"\b[A-Za-z]+[A-Z][A-Za-z0-9]*\b",
            " __id__ ",
            text
        )
        text = re.sub(
            r"\b[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+\b",
            " __id__ ",
            text
        )
        text = re.sub(
            r"\b[A-Za-z_][A-Za-z0-9_]*\s*\(",
            " __id__ (",
            text
        )
        text = re.sub(
            r"\b(?:line|lines|row|rows|step|turn|epoch|port|status|code)\s*#?\s*\d+\b",
            " __numref__ ",
            text,
            flags=re.IGNORECASE
        )
        text = re.sub(
            r"(?<![A-Za-z가-힣])[-+]?\d+(?:\.\d+)?(?![A-Za-z가-힣])",
            " __num__ ",
            text
        )

        text = text.lower()

        if aggressive:
            filler_pattern = (
                r"\b(?:please|pls|can|could|would|you|just|quick|quickly|"
                r"also|now|okay|ok|well|then)\b"
                r"|(?<![가-힣])(?:좀|한번|이제|그냥|일단|오케이)(?![가-힣])"
            )
            text = re.sub(
                filler_pattern,
                " ",
                text,
                flags=re.IGNORECASE
            )

        text = re.sub(
            r"[^\w가-힣]+",
            " ",
            text,
            flags=re.UNICODE
        )
        text = re.sub(
            r"(?:__id__\s+){2,}",
            "__id__ ",
            text
        )
        text = re.sub(
            r"(?:__num__\s+){2,}",
            "__num__ ",
            text
        )
        text = re.sub(
            r"\s+",
            " ",
            text
        ).strip()

        return text


    def _template_base_values(self, frame):
        prompts = frame.get(
            "current_prompt",
            pd.Series(
                [""] * len(frame),
                index=frame.index
            )
        ).fillna("").astype(str).tolist()

        strict_templates = [
            self._normalize_prompt_template(
                value,
                aggressive=False
            )
            for value in prompts
        ]
        loose_templates = [
            self._normalize_prompt_template(
                value,
                aggressive=True
            )
            for value in prompts
        ]

        def column_values(column_name):
            if column_name not in frame.columns:
                return ["unknown"] * len(frame)
            return (
                frame[column_name]
                .fillna("unknown")
                .astype(str)
                .tolist()
            )

        return {
            "strict": strict_templates,
            "loose": loose_templates,
            "last_action": column_values(
                "last_action"
            ),
            "last_action_pair": column_values(
                "last_action_pair"
            ),
            "last_result_type": column_values(
                "last_result_type"
            ),
            "primary_prompt_hint": column_values(
                "primary_prompt_hint"
            )
        }


    def _get_template_specs(self):
        return [
            (
                "strict_action_pair_result",
                (
                    "strict",
                    "last_action_pair",
                    "last_result_type"
                ),
                7
            ),
            (
                "strict_action_pair",
                (
                    "strict",
                    "last_action_pair"
                ),
                6
            ),
            (
                "strict_action_result",
                (
                    "strict",
                    "last_action",
                    "last_result_type"
                ),
                6
            ),
            (
                "strict_action_hint",
                (
                    "strict",
                    "last_action",
                    "primary_prompt_hint"
                ),
                5
            ),
            (
                "strict_action",
                (
                    "strict",
                    "last_action"
                ),
                4
            ),
            (
                "strict_only",
                ("strict",),
                3
            ),
            (
                "loose_action",
                (
                    "loose",
                    "last_action"
                ),
                2
            ),
            (
                "loose_only",
                ("loose",),
                1
            )
        ]


    @staticmethod
    def _template_key(
        values,
        fields,
        row_index
    ):
        return tuple(
            values[field_name][row_index]
            for field_name in fields
        )


    def _fit_template_tables(
        self,
        frame,
        y
    ):
        train_frame = frame.reset_index(
            drop=True
        )
        labels = (
            pd.Series(y)
            .reset_index(drop=True)
            .astype(str)
        )

        if len(train_frame) != len(labels):
            raise ValueError(
                "template memory 학습 행 수 불일치"
            )

        class_to_index = {
            class_name: class_index
            for class_index, class_name
            in enumerate(self.classes_)
        }
        label_indices = np.asarray(
            [
                class_to_index[label]
                for label in labels
            ],
            dtype=np.int16
        )

        values = self._template_base_values(
            train_frame
        )
        specs = self._get_template_specs()

        self.template_tables_ = {}
        self.template_spec_specificity_ = {}
        self.template_spec_fields_ = {}

        for spec_name, fields, specificity in specs:
            counts = {}

            for row_index in range(len(train_frame)):
                key = self._template_key(
                    values,
                    fields,
                    row_index
                )

                if (
                    len(key) == 0
                    or key[0] == ""
                ):
                    continue

                if key not in counts:
                    counts[key] = np.zeros(
                        len(self.classes_),
                        dtype=np.uint16
                    )

                class_index = int(
                    label_indices[row_index]
                )

                if counts[key][class_index] < 65535:
                    counts[key][class_index] += 1

            table = {}

            for key, class_counts in counts.items():
                support = int(
                    class_counts.sum()
                )

                if support < self.template_table_min_support:
                    continue

                top_index = int(
                    np.argmax(class_counts)
                )
                top_count = int(
                    class_counts[top_index]
                )
                purity = float(
                    top_count / support
                )

                table[key] = (
                    support,
                    purity,
                    top_index
                )

            self.template_tables_[spec_name] = table
            self.template_spec_specificity_[spec_name] = int(
                specificity
            )
            self.template_spec_fields_[spec_name] = tuple(
                fields
            )

            del counts

        self.template_table_sizes_ = {
            spec_name: len(table)
            for spec_name, table
            in self.template_tables_.items()
        }

        return self


    def _predict_template_scores(
        self,
        frame,
        min_support=None,
        min_purity=None
    ):
        if min_support is None:
            min_support = self.template_min_support
        if min_purity is None:
            min_purity = self.template_min_purity

        min_support = int(min_support)
        min_purity = float(min_purity)

        values = self._template_base_values(
            frame.reset_index(drop=True)
        )
        specs = self._get_template_specs()

        row_count = len(frame)
        scores = np.zeros(
            (
                row_count,
                len(self.classes_)
            ),
            dtype=np.float32
        )
        matched_mask = np.zeros(
            row_count,
            dtype=bool
        )
        top_indices = np.full(
            row_count,
            -1,
            dtype=np.int16
        )
        supports = np.zeros(
            row_count,
            dtype=np.int32
        )
        purities = np.zeros(
            row_count,
            dtype=np.float32
        )
        matched_specs = np.full(
            row_count,
            "",
            dtype=object
        )

        for row_index in range(row_count):
            best_entry = None
            best_quality = None
            best_spec_name = ""

            for spec_name, fields, specificity in specs:
                key = self._template_key(
                    values,
                    fields,
                    row_index
                )
                entry = self.template_tables_[
                    spec_name
                ].get(key)

                if entry is None:
                    continue

                support, purity, top_index = entry

                if support < min_support:
                    continue
                if purity + 1e-12 < min_purity:
                    continue

                quality = (
                    float(purity)
                    + 0.018 * math.log1p(support)
                    + 0.004 * float(specificity)
                )

                quality_key = (
                    quality,
                    purity,
                    support,
                    specificity
                )

                if (
                    best_quality is None
                    or quality_key > best_quality
                ):
                    best_quality = quality_key
                    best_entry = entry
                    best_spec_name = spec_name

            if best_entry is None:
                continue

            support, purity, top_index = best_entry
            reliability = (
                max(
                    0.0,
                    (
                        float(purity)
                        - 1.0 / len(self.classes_)
                    )
                    / (
                        1.0
                        - 1.0 / len(self.classes_)
                    )
                )
                * min(
                    2.5,
                    0.85
                    + 0.45 * math.log1p(support)
                )
            )

            scores[
                row_index,
                int(top_index)
            ] = float(reliability)
            matched_mask[row_index] = True
            top_indices[row_index] = int(top_index)
            supports[row_index] = int(support)
            purities[row_index] = float(purity)
            matched_specs[row_index] = best_spec_name

        return {
            "scores": scores,
            "matched_mask": matched_mask,
            "top_indices": top_indices,
            "supports": supports,
            "purities": purities,
            "matched_specs": matched_specs
        }


    @staticmethod
    def _top_margin(scores):
        scores = np.asarray(
            scores,
            dtype=np.float32
        )
        top_two = np.partition(
            scores,
            kth=-2,
            axis=1
        )[:, -2:]

        return (
            np.max(top_two, axis=1)
            - np.min(top_two, axis=1)
        )


    def _apply_template_mode(
        self,
        v7_scores,
        template_result,
        mode=None,
        blend_weight=None,
        override_margin=None
    ):
        if mode is None:
            mode = self.template_mode
        if blend_weight is None:
            blend_weight = self.template_blend_weight
        if override_margin is None:
            override_margin = self.template_override_margin

        baseline_predictions = self.classes_[
            np.argmax(
                v7_scores,
                axis=1
            )
        ]

        if mode == "off":
            return baseline_predictions

        if mode == "score":
            combined_scores = (
                v7_scores
                + float(blend_weight)
                * template_result["scores"]
            )
            return self.classes_[
                np.argmax(
                    combined_scores,
                    axis=1
                )
            ]

        predictions = baseline_predictions.copy()
        override_mask = template_result[
            "matched_mask"
        ].copy()

        if mode == "override_uncertain":
            if override_margin is None:
                raise ValueError(
                    "override_uncertain에는 margin이 필요합니다."
                )
            override_mask &= (
                self._top_margin(v7_scores)
                <= float(override_margin)
            )
        elif mode != "override_all":
            raise ValueError(
                "알 수 없는 template mode: "
                + str(mode)
            )

        selected_indices = np.where(
            override_mask
        )[0]
        selected_top_indices = template_result[
            "top_indices"
        ][selected_indices]

        predictions[selected_indices] = self.classes_[
            selected_top_indices
        ]

        return predictions


    def fit_with_validation(
        self,
        train_frame,
        train_y,
        valid_frame,
        valid_y,
        blend_candidates,
        transition_blend_candidates,
        rule_blend_candidates,
        template_min_support_candidates,
        template_min_purity_candidates,
        template_blend_candidates,
        template_override_margin_candidates,
        template_min_matched_rows=50
    ):
        super().fit_with_validation(
            train_frame=train_frame,
            train_y=train_y,
            valid_frame=valid_frame,
            valid_y=valid_y,
            blend_candidates=blend_candidates,
            transition_blend_candidates=(
                transition_blend_candidates
            ),
            rule_blend_candidates=(
                rule_blend_candidates
            )
        )

        self._fit_template_tables(
            train_frame,
            train_y
        )

        v7_control_scores = (
            self.validation_v6_control_scores_
            + float(self.transition_blend_weight)
            * self.validation_transition_scores_
            + float(self.rule_blend_weight)
            * self.validation_rule_scores_
        )

        valid_y_array = np.asarray(
            pd.Series(valid_y).astype(str)
        )
        v7_predictions = self.classes_[
            np.argmax(v7_control_scores, axis=1)
        ]

        self.validation_v7_control_f1_ = float(
            f1_score(
                valid_y_array,
                v7_predictions,
                average="macro"
            )
        )
        self.validation_v7_control_accuracy_ = float(
            accuracy_score(
                valid_y_array,
                v7_predictions
            )
        )
        self.validation_v7_control_scores_ = (
            v7_control_scores
        )
        self.validation_v7_control_predictions_ = (
            v7_predictions
        )

        search_rows = [{
            "template_mode": "off",
            "template_min_support": 0,
            "template_min_purity": 0.0,
            "template_blend_weight": 0.0,
            "template_override_margin": np.nan,
            "matched_rows": 0,
            "coverage": 0.0,
            "template_matched_accuracy": np.nan,
            "v7_matched_accuracy": np.nan,
            "macro_f1": self.validation_v7_control_f1_,
            "accuracy": self.validation_v7_control_accuracy_
        }]

        best_record = search_rows[0].copy()
        best_predictions = v7_predictions.copy()
        best_template_result = None

        for min_support in template_min_support_candidates:
            for min_purity in template_min_purity_candidates:
                template_result = (
                    self._predict_template_scores(
                        valid_frame,
                        min_support=min_support,
                        min_purity=min_purity
                    )
                )

                matched_mask = template_result[
                    "matched_mask"
                ]
                matched_rows = int(
                    matched_mask.sum()
                )

                if matched_rows < int(
                    template_min_matched_rows
                ):
                    continue

                coverage = float(
                    matched_rows / len(valid_frame)
                )
                template_predictions = self.classes_[
                    template_result["top_indices"][
                        matched_mask
                    ]
                ]
                template_matched_accuracy = float(
                    accuracy_score(
                        valid_y_array[matched_mask],
                        template_predictions
                    )
                )
                v7_matched_accuracy = float(
                    accuracy_score(
                        valid_y_array[matched_mask],
                        v7_predictions[matched_mask]
                    )
                )

                candidate_modes = [
                    (
                        "score",
                        float(weight),
                        None
                    )
                    for weight in template_blend_candidates
                    if float(weight) > 0.0
                ]
                candidate_modes.append(
                    (
                        "override_all",
                        0.0,
                        None
                    )
                )
                candidate_modes.extend([
                    (
                        "override_uncertain",
                        0.0,
                        float(margin)
                    )
                    for margin in (
                        template_override_margin_candidates
                    )
                ])

                for mode, blend_weight, margin in candidate_modes:
                    predictions = self._apply_template_mode(
                        v7_scores=v7_control_scores,
                        template_result=template_result,
                        mode=mode,
                        blend_weight=blend_weight,
                        override_margin=margin
                    )
                    macro_f1 = float(
                        f1_score(
                            valid_y_array,
                            predictions,
                            average="macro"
                        )
                    )
                    accuracy = float(
                        accuracy_score(
                            valid_y_array,
                            predictions
                        )
                    )

                    record = {
                        "template_mode": mode,
                        "template_min_support": int(
                            min_support
                        ),
                        "template_min_purity": float(
                            min_purity
                        ),
                        "template_blend_weight": float(
                            blend_weight
                        ),
                        "template_override_margin": (
                            np.nan
                            if margin is None
                            else float(margin)
                        ),
                        "matched_rows": matched_rows,
                        "coverage": coverage,
                        "template_matched_accuracy": (
                            template_matched_accuracy
                        ),
                        "v7_matched_accuracy": (
                            v7_matched_accuracy
                        ),
                        "macro_f1": macro_f1,
                        "accuracy": accuracy
                    }
                    search_rows.append(record)

                    complexity = (
                        float(blend_weight)
                        + (
                            0.25
                            if mode.startswith("override")
                            else 0.0
                        )
                    )
                    record_key = (
                        macro_f1,
                        accuracy,
                        template_matched_accuracy,
                        coverage,
                        -complexity,
                        int(min_support),
                        float(min_purity)
                    )
                    best_key = (
                        best_record["macro_f1"],
                        best_record["accuracy"],
                        (
                            -1.0
                            if pd.isna(
                                best_record[
                                    "template_matched_accuracy"
                                ]
                            )
                            else best_record[
                                "template_matched_accuracy"
                            ]
                        ),
                        best_record["coverage"],
                        -(
                            best_record[
                                "template_blend_weight"
                            ]
                            + (
                                0.25
                                if str(
                                    best_record[
                                        "template_mode"
                                    ]
                                ).startswith("override")
                                else 0.0
                            )
                        ),
                        best_record[
                            "template_min_support"
                        ],
                        best_record[
                            "template_min_purity"
                        ]
                    )

                    if record_key > best_key:
                        best_record = record.copy()
                        best_predictions = predictions.copy()
                        best_template_result = {
                            key: (
                                value.copy()
                                if hasattr(value, "copy")
                                else value
                            )
                            for key, value
                            in template_result.items()
                        }

        self.template_mode = str(
            best_record["template_mode"]
        )
        self.template_min_support = int(
            best_record["template_min_support"]
            if best_record["template_mode"] != "off"
            else 5
        )
        self.template_min_purity = float(
            best_record["template_min_purity"]
            if best_record["template_mode"] != "off"
            else 0.90
        )
        self.template_blend_weight = float(
            best_record["template_blend_weight"]
        )
        self.template_override_margin = (
            None
            if pd.isna(
                best_record[
                    "template_override_margin"
                ]
            )
            else float(
                best_record[
                    "template_override_margin"
                ]
            )
        )

        self.validation_template_search_history_ = (
            pd.DataFrame(search_rows)
            .sort_values(
                [
                    "macro_f1",
                    "accuracy",
                    "template_matched_accuracy",
                    "coverage"
                ],
                ascending=[
                    False,
                    False,
                    False,
                    False
                ],
                na_position="last"
            )
            .reset_index(drop=True)
        )
        self.validation_template_best_record_ = (
            best_record.copy()
        )
        self.validation_template_best_predictions_ = (
            best_predictions
        )
        self.validation_template_best_result_ = (
            best_template_result
        )

        return self


    def fit(self, frame, y):
        super().fit(
            frame,
            y
        )
        self._fit_template_tables(
            frame,
            y
        )
        return self


    def predict(self, frame):
        (
            base_scores,
            finetuned_scores,
            transition_scores,
            rule_scores
        ) = self.decision_function_components(
            frame
        )

        v7_scores = (
            base_scores
            + float(self.semantic_blend_weight)
            * finetuned_scores
            + float(self.transition_blend_weight)
            * transition_scores
            + float(self.rule_blend_weight)
            * rule_scores
        )

        if self.template_mode == "off":
            return self.classes_[
                np.argmax(v7_scores, axis=1)
            ]

        template_result = self._predict_template_scores(
            frame,
            min_support=self.template_min_support,
            min_purity=self.template_min_purity
        )

        return self._apply_template_mode(
            v7_scores=v7_scores,
            template_result=template_result,
            mode=self.template_mode,
            blend_weight=self.template_blend_weight,
            override_margin=self.template_override_margin
        )


class V9RetrievalMemoryEnsembleClassifier(
    V8TemplateMemoryEnsembleClassifier
):

    def __init__(
        self,
        model_name,
        revision,
        semantic_blend_weight=0.75,
        transition_blend_weight=0.30,
        rule_blend_weight=0.00,
        template_mode="off",
        template_blend_weight=0.00,
        template_min_support=5,
        template_min_purity=0.90,
        template_override_margin=None,
        template_table_min_support=2,
        retrieval_k=5,
        retrieval_min_similarity=0.75,
        retrieval_min_purity=0.67,
        retrieval_blend_weight=0.00,
        retrieval_search_batch_size=512,
        retrieval_max_per_class=2000,
        transition_alpha=12.0,
        transition_component_weights=None,
        num_train_epochs=2,
        max_length=192,
        train_batch_size=8,
        inference_batch_size=32,
        gradient_accumulation_steps=6,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.06,
        max_grad_norm=1.0,
        random_state=42,
        release_after_predict=True
    ):
        super().__init__(
            model_name=model_name,
            revision=revision,
            semantic_blend_weight=semantic_blend_weight,
            transition_blend_weight=transition_blend_weight,
            rule_blend_weight=rule_blend_weight,
            template_mode=template_mode,
            template_blend_weight=template_blend_weight,
            template_min_support=template_min_support,
            template_min_purity=template_min_purity,
            template_override_margin=template_override_margin,
            template_table_min_support=template_table_min_support,
            transition_alpha=transition_alpha,
            transition_component_weights=transition_component_weights,
            num_train_epochs=num_train_epochs,
            max_length=max_length,
            train_batch_size=train_batch_size,
            inference_batch_size=inference_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            warmup_ratio=warmup_ratio,
            max_grad_norm=max_grad_norm,
            random_state=random_state,
            release_after_predict=release_after_predict
        )

        self.retrieval_k = int(retrieval_k)
        self.retrieval_min_similarity = float(
            retrieval_min_similarity
        )
        self.retrieval_min_purity = float(
            retrieval_min_purity
        )
        self.retrieval_blend_weight = float(
            retrieval_blend_weight
        )
        self.retrieval_search_batch_size = int(
            retrieval_search_batch_size
        )
        self.retrieval_max_per_class = int(
            retrieval_max_per_class
        )


    def _predict_logits_and_embeddings_with_model(
        self,
        model,
        tokenizer,
        device,
        texts,
        batch_size=None
    ):
        if batch_size is None:
            batch_size = self.inference_batch_size

        normalized_texts = self._normalize_texts(texts)
        logits_batches = []
        embedding_batches = []
        predict_start_time = time.time()

        model.eval()

        with torch.inference_mode():
            for start_index in range(
                0,
                len(normalized_texts),
                batch_size
            ):
                batch_texts = normalized_texts[
                    start_index:
                    start_index + batch_size
                ]

                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt"
                )

                encoded = {
                    key: value.to(
                        device,
                        non_blocking=True
                    )
                    for key, value in encoded.items()
                }

                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=(device.type == "cuda")
                ):
                    outputs = model(
                        **encoded,
                        output_hidden_states=True,
                        return_dict=True
                    )

                logits = outputs.logits.float()
                hidden = outputs.hidden_states[-1].float()
                attention_mask = (
                    encoded["attention_mask"]
                    .unsqueeze(-1)
                    .float()
                )
                pooled = (
                    (hidden * attention_mask).sum(dim=1)
                    / attention_mask.sum(dim=1).clamp_min(1.0)
                )
                pooled = torch.nn.functional.normalize(
                    pooled,
                    p=2,
                    dim=1
                )

                logits_batches.append(
                    logits.cpu().numpy()
                )
                embedding_batches.append(
                    pooled.half().cpu().numpy()
                )

                del outputs
                del hidden
                del pooled

        if len(logits_batches) == 0:
            logits_array = np.zeros(
                (0, len(self.classes_)),
                dtype=np.float32
            )
            embedding_dim = int(
                getattr(
                    model.config,
                    "hidden_size",
                    768
                )
            )
            embeddings_array = np.zeros(
                (0, embedding_dim),
                dtype=np.float16
            )
        else:
            logits_array = np.vstack(
                logits_batches
            ).astype(np.float32, copy=False)
            embeddings_array = np.vstack(
                embedding_batches
            ).astype(np.float16, copy=False)

        elapsed_sec = time.time() - predict_start_time
        print(
            "E5 logits+retrieval embedding 완료:",
            len(normalized_texts),
            "건 |",
            round(elapsed_sec, 2),
            "초 |",
            round(
                len(normalized_texts)
                / max(elapsed_sec, 1e-9),
                2
            ),
            "rows/sec"
        )

        return logits_array, embeddings_array


    def _encode_retrieval_embeddings(self, frame):
        self._build_runtime_classifier()

        _, embeddings = (
            self._predict_logits_and_embeddings_with_model(
                model=self._runtime_model,
                tokenizer=self._runtime_tokenizer,
                device=self._runtime_device,
                texts=frame["candidate_semantic_text"],
                batch_size=self.inference_batch_size
            )
        )

        if self.release_after_predict:
            self._release_runtime_classifier()

        return embeddings


    def _predict_finetuned_scores(self, frame):
        self._build_runtime_classifier()

        logits, embeddings = (
            self._predict_logits_and_embeddings_with_model(
                model=self._runtime_model,
                tokenizer=self._runtime_tokenizer,
                device=self._runtime_device,
                texts=frame["candidate_semantic_text"],
                batch_size=self.inference_batch_size
            )
        )

        self._last_query_embeddings_ = embeddings

        if self.release_after_predict:
            self._release_runtime_classifier()

        return self._row_normalize_scores(logits)


    def _fit_retrieval_memory(
        self,
        frame,
        y,
        embeddings=None
    ):
        if embeddings is None:
            embeddings = self._encode_retrieval_embeddings(
                frame
            )

        if len(embeddings) != len(frame):
            raise ValueError(
                "retrieval memory embedding 행 수 불일치"
            )

        class_to_index = {
            class_name: class_index
            for class_index, class_name
            in enumerate(self.classes_)
        }

        all_embeddings = np.asarray(
            embeddings,
            dtype=np.float16
        )
        all_label_indices = np.asarray(
            [
                class_to_index[str(value)]
                for value in pd.Series(y).astype(str)
            ],
            dtype=np.int16
        )

        # Macro-F1에 맞춰 majority class가 retrieval corpus를
        # 독점하지 않도록 클래스별 최대 개수를 동일하게 제한한다.
        rng = np.random.default_rng(self.random_state)
        selected_indices = []

        for class_index in range(len(self.classes_)):
            class_rows = np.where(
                all_label_indices == class_index
            )[0]

            if len(class_rows) > self.retrieval_max_per_class:
                class_rows = rng.choice(
                    class_rows,
                    size=self.retrieval_max_per_class,
                    replace=False
                )

            selected_indices.extend(
                class_rows.tolist()
            )

        selected_indices = np.asarray(
            sorted(selected_indices),
            dtype=np.int64
        )

        self.retrieval_memory_embeddings_ = (
            all_embeddings[selected_indices]
        )
        self.retrieval_memory_label_indices_ = (
            all_label_indices[selected_indices]
        )
        self.retrieval_memory_size_ = int(
            len(self.retrieval_memory_label_indices_)
        )
        self.retrieval_embedding_dim_ = int(
            self.retrieval_memory_embeddings_.shape[1]
        )

        print(
            "retrieval memory 저장:",
            self.retrieval_memory_size_,
            "건 x",
            self.retrieval_embedding_dim_,
            "차원 |",
            round(
                self.retrieval_memory_embeddings_.nbytes
                / (1024 ** 2),
                2
            ),
            "MB"
        )

        return self


    def _retrieval_topk(
        self,
        query_embeddings,
        max_k
    ):
        max_k = min(
            int(max_k),
            int(self.retrieval_memory_size_)
        )

        if max_k <= 0:
            raise ValueError(
                "retrieval max_k는 1 이상이어야 합니다."
            )

        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        memory_tensor = torch.from_numpy(
            self.retrieval_memory_embeddings_
        ).to(device)

        if device.type == "cuda":
            memory_tensor = memory_tensor.half()
        else:
            memory_tensor = memory_tensor.float()

        similarity_batches = []
        index_batches = []
        search_start_time = time.time()

        with torch.inference_mode():
            for start_index in range(
                0,
                len(query_embeddings),
                self.retrieval_search_batch_size
            ):
                query_batch = torch.from_numpy(
                    np.asarray(
                        query_embeddings[
                            start_index:
                            start_index
                            + self.retrieval_search_batch_size
                        ],
                        dtype=np.float16
                    )
                ).to(device)

                if device.type == "cuda":
                    query_batch = query_batch.half()
                else:
                    query_batch = query_batch.float()

                similarities = torch.matmul(
                    query_batch,
                    memory_tensor.T
                )
                top_values, top_indices = torch.topk(
                    similarities,
                    k=max_k,
                    dim=1,
                    largest=True,
                    sorted=True
                )

                similarity_batches.append(
                    top_values.float().cpu().numpy()
                )
                index_batches.append(
                    top_indices.int().cpu().numpy()
                )

                del query_batch
                del similarities
                del top_values
                del top_indices

        del memory_tensor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        elapsed_sec = time.time() - search_start_time
        print(
            "retrieval Top-k 검색 완료:",
            len(query_embeddings),
            "queries x",
            self.retrieval_memory_size_,
            "memory |",
            round(elapsed_sec, 2),
            "초"
        )

        return (
            np.vstack(similarity_batches).astype(
                np.float32,
                copy=False
            ),
            np.vstack(index_batches).astype(
                np.int32,
                copy=False
            )
        )


    def _retrieval_scores_from_topk(
        self,
        top_similarities,
        top_indices,
        k=None,
        min_similarity=None,
        min_purity=None
    ):
        if k is None:
            k = self.retrieval_k
        if min_similarity is None:
            min_similarity = self.retrieval_min_similarity
        if min_purity is None:
            min_purity = self.retrieval_min_purity

        k = min(int(k), top_similarities.shape[1])
        min_similarity = float(min_similarity)
        min_purity = float(min_purity)

        row_count = len(top_similarities)
        class_count = len(self.classes_)
        scores = np.zeros(
            (row_count, class_count),
            dtype=np.float32
        )
        matched_mask = np.zeros(row_count, dtype=bool)
        top_labels = np.full(row_count, -1, dtype=np.int16)
        top_sim_values = np.zeros(row_count, dtype=np.float32)
        vote_purities = np.zeros(row_count, dtype=np.float32)

        memory_labels = self.retrieval_memory_label_indices_

        for row_index in range(row_count):
            similarities = top_similarities[row_index, :k]
            indices = top_indices[row_index, :k]
            valid_mask = similarities >= min_similarity

            if not valid_mask.any():
                continue

            similarities = similarities[valid_mask]
            indices = indices[valid_mask]
            labels = memory_labels[indices]

            scaled = (
                np.maximum(
                    similarities - min_similarity,
                    0.0
                )
                / max(1.0 - min_similarity, 1e-6)
            )
            weights = np.square(scaled + 0.05)
            votes = np.bincount(
                labels.astype(np.int64),
                weights=weights.astype(np.float64),
                minlength=class_count
            ).astype(np.float32)

            vote_sum = float(votes.sum())
            if vote_sum <= 0.0:
                continue

            top_label = int(np.argmax(votes))
            vote_purity = float(votes[top_label] / vote_sum)

            if vote_purity + 1e-12 < min_purity:
                continue

            probabilities = (
                votes + 0.02
            ) / (
                vote_sum + 0.02 * class_count
            )
            log_scores = np.log(
                probabilities + 1e-8
            ).reshape(1, -1)
            normalized_scores = self._row_normalize_scores(
                log_scores
            )[0]

            top_similarity = float(similarities[0])
            similarity_confidence = float(
                np.clip(
                    (
                        top_similarity - min_similarity
                    ) / max(
                        1.0 - min_similarity,
                        1e-6
                    ),
                    0.0,
                    1.0
                )
            )
            reliability = (
                0.35 + 0.65 * similarity_confidence
            ) * vote_purity

            scores[row_index] = (
                normalized_scores
                * float(reliability)
            )
            matched_mask[row_index] = True
            top_labels[row_index] = top_label
            top_sim_values[row_index] = top_similarity
            vote_purities[row_index] = vote_purity

        return {
            "scores": scores,
            "matched_mask": matched_mask,
            "top_labels": top_labels,
            "top_similarities": top_sim_values,
            "vote_purities": vote_purities
        }


    def _apply_v8_template_to_scores(
        self,
        v7_scores,
        frame
    ):
        if self.template_mode == "off":
            return self.classes_[
                np.argmax(v7_scores, axis=1)
            ]

        template_result = self._predict_template_scores(
            frame,
            min_support=self.template_min_support,
            min_purity=self.template_min_purity
        )

        return self._apply_template_mode(
            v7_scores=v7_scores,
            template_result=template_result,
            mode=self.template_mode,
            blend_weight=self.template_blend_weight,
            override_margin=self.template_override_margin
        )


    def fit_with_validation(
        self,
        train_frame,
        train_y,
        valid_frame,
        valid_y,
        blend_candidates,
        transition_blend_candidates,
        rule_blend_candidates,
        template_min_support_candidates,
        template_min_purity_candidates,
        template_blend_candidates,
        template_override_margin_candidates,
        retrieval_k_candidates,
        retrieval_min_similarity_candidates,
        retrieval_min_purity_candidates,
        retrieval_blend_candidates,
        template_min_matched_rows=50,
        retrieval_min_matched_rows=100
    ):
        super().fit_with_validation(
            train_frame=train_frame,
            train_y=train_y,
            valid_frame=valid_frame,
            valid_y=valid_y,
            blend_candidates=blend_candidates,
            transition_blend_candidates=(
                transition_blend_candidates
            ),
            rule_blend_candidates=rule_blend_candidates,
            template_min_support_candidates=(
                template_min_support_candidates
            ),
            template_min_purity_candidates=(
                template_min_purity_candidates
            ),
            template_blend_candidates=(
                template_blend_candidates
            ),
            template_override_margin_candidates=(
                template_override_margin_candidates
            ),
            template_min_matched_rows=(
                template_min_matched_rows
            )
        )

        valid_y_array = np.asarray(
            pd.Series(valid_y).astype(str)
        )
        v8_predictions = (
            self.validation_template_best_predictions_
        )
        self.validation_v8_control_f1_ = float(
            f1_score(
                valid_y_array,
                v8_predictions,
                average="macro"
            )
        )
        self.validation_v8_control_accuracy_ = float(
            accuracy_score(
                valid_y_array,
                v8_predictions
            )
        )
        self.validation_v8_control_predictions_ = (
            v8_predictions.copy()
        )

        print("=" * 80)
        print("v9 retrieval memory embedding 생성")
        print("=" * 80)

        train_embeddings = self._encode_retrieval_embeddings(
            train_frame
        )
        valid_embeddings = self._encode_retrieval_embeddings(
            valid_frame
        )
        self._fit_retrieval_memory(
            train_frame,
            train_y,
            embeddings=train_embeddings
        )

        max_k = int(max(retrieval_k_candidates))
        top_similarities, top_indices = self._retrieval_topk(
            valid_embeddings,
            max_k=max_k
        )

        v7_scores = self.validation_v7_control_scores_
        search_rows = [{
            "retrieval_k": 0,
            "retrieval_min_similarity": 0.0,
            "retrieval_min_purity": 0.0,
            "retrieval_blend_weight": 0.0,
            "matched_rows": 0,
            "coverage": 0.0,
            "retrieval_matched_accuracy": np.nan,
            "v8_matched_accuracy": np.nan,
            "macro_f1": self.validation_v8_control_f1_,
            "accuracy": self.validation_v8_control_accuracy_
        }]

        best_record = search_rows[0].copy()
        best_predictions = v8_predictions.copy()
        best_retrieval_result = None

        for k in retrieval_k_candidates:
            for min_similarity in (
                retrieval_min_similarity_candidates
            ):
                for min_purity in (
                    retrieval_min_purity_candidates
                ):
                    retrieval_result = (
                        self._retrieval_scores_from_topk(
                            top_similarities=top_similarities,
                            top_indices=top_indices,
                            k=k,
                            min_similarity=min_similarity,
                            min_purity=min_purity
                        )
                    )
                    matched_mask = retrieval_result[
                        "matched_mask"
                    ]
                    matched_rows = int(matched_mask.sum())

                    if matched_rows < int(
                        retrieval_min_matched_rows
                    ):
                        continue

                    coverage = float(
                        matched_rows / len(valid_frame)
                    )
                    retrieval_predictions = self.classes_[
                        retrieval_result["top_labels"][
                            matched_mask
                        ]
                    ]
                    retrieval_matched_accuracy = float(
                        accuracy_score(
                            valid_y_array[matched_mask],
                            retrieval_predictions
                        )
                    )
                    v8_matched_accuracy = float(
                        accuracy_score(
                            valid_y_array[matched_mask],
                            v8_predictions[matched_mask]
                        )
                    )

                    for blend_weight in retrieval_blend_candidates:
                        if float(blend_weight) <= 0.0:
                            continue

                        adjusted_v7_scores = (
                            v7_scores
                            + float(blend_weight)
                            * retrieval_result["scores"]
                        )
                        predictions = (
                            self._apply_v8_template_to_scores(
                                adjusted_v7_scores,
                                valid_frame
                            )
                        )
                        macro_f1 = float(
                            f1_score(
                                valid_y_array,
                                predictions,
                                average="macro"
                            )
                        )
                        accuracy = float(
                            accuracy_score(
                                valid_y_array,
                                predictions
                            )
                        )

                        record = {
                            "retrieval_k": int(k),
                            "retrieval_min_similarity": float(
                                min_similarity
                            ),
                            "retrieval_min_purity": float(
                                min_purity
                            ),
                            "retrieval_blend_weight": float(
                                blend_weight
                            ),
                            "matched_rows": matched_rows,
                            "coverage": coverage,
                            "retrieval_matched_accuracy": (
                                retrieval_matched_accuracy
                            ),
                            "v8_matched_accuracy": (
                                v8_matched_accuracy
                            ),
                            "macro_f1": macro_f1,
                            "accuracy": accuracy
                        }
                        search_rows.append(record)

                        record_key = (
                            macro_f1,
                            accuracy,
                            retrieval_matched_accuracy,
                            coverage,
                            -float(blend_weight),
                            -int(k),
                            float(min_similarity),
                            float(min_purity)
                        )
                        best_key = (
                            best_record["macro_f1"],
                            best_record["accuracy"],
                            (
                                -1.0
                                if pd.isna(
                                    best_record[
                                        "retrieval_matched_accuracy"
                                    ]
                                )
                                else best_record[
                                    "retrieval_matched_accuracy"
                                ]
                            ),
                            best_record["coverage"],
                            -best_record[
                                "retrieval_blend_weight"
                            ],
                            -best_record["retrieval_k"],
                            best_record[
                                "retrieval_min_similarity"
                            ],
                            best_record[
                                "retrieval_min_purity"
                            ]
                        )

                        if record_key > best_key:
                            best_record = record.copy()
                            best_predictions = predictions.copy()
                            best_retrieval_result = {
                                key: (
                                    value.copy()
                                    if hasattr(value, "copy")
                                    else value
                                )
                                for key, value
                                in retrieval_result.items()
                            }

        self.retrieval_k = int(
            best_record["retrieval_k"]
            if best_record["retrieval_k"] > 0
            else 5
        )
        self.retrieval_min_similarity = float(
            best_record["retrieval_min_similarity"]
            if best_record["retrieval_k"] > 0
            else 0.75
        )
        self.retrieval_min_purity = float(
            best_record["retrieval_min_purity"]
            if best_record["retrieval_k"] > 0
            else 0.67
        )
        self.retrieval_blend_weight = float(
            best_record["retrieval_blend_weight"]
        )

        self.validation_retrieval_search_history_ = (
            pd.DataFrame(search_rows)
            .sort_values(
                [
                    "macro_f1",
                    "accuracy",
                    "retrieval_matched_accuracy",
                    "coverage"
                ],
                ascending=[False, False, False, False],
                na_position="last"
            )
            .reset_index(drop=True)
        )
        self.validation_retrieval_best_record_ = (
            best_record.copy()
        )
        self.validation_retrieval_best_predictions_ = (
            best_predictions
        )
        self.validation_retrieval_best_result_ = (
            best_retrieval_result
        )

        self._last_query_embeddings_ = None
        del train_embeddings
        del valid_embeddings
        del top_similarities
        del top_indices
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return self


    def fit(self, frame, y):
        super().fit(frame, y)
        memory_embeddings = self._encode_retrieval_embeddings(
            frame
        )
        self._fit_retrieval_memory(
            frame,
            y,
            embeddings=memory_embeddings
        )
        del memory_embeddings
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self


    def predict(self, frame):
        (
            base_scores,
            finetuned_scores,
            transition_scores,
            rule_scores
        ) = self.decision_function_components(frame)

        v7_scores = (
            base_scores
            + float(self.semantic_blend_weight)
            * finetuned_scores
            + float(self.transition_blend_weight)
            * transition_scores
            + float(self.rule_blend_weight)
            * rule_scores
        )

        if self.retrieval_blend_weight > 0.0:
            query_embeddings = getattr(
                self,
                "_last_query_embeddings_",
                None
            )
            if query_embeddings is None:
                query_embeddings = (
                    self._encode_retrieval_embeddings(frame)
                )

            top_similarities, top_indices = self._retrieval_topk(
                query_embeddings,
                max_k=self.retrieval_k
            )
            retrieval_result = (
                self._retrieval_scores_from_topk(
                    top_similarities=top_similarities,
                    top_indices=top_indices,
                    k=self.retrieval_k,
                    min_similarity=(
                        self.retrieval_min_similarity
                    ),
                    min_purity=self.retrieval_min_purity
                )
            )
            v7_scores = (
                v7_scores
                + float(self.retrieval_blend_weight)
                * retrieval_result["scores"]
            )

            del top_similarities
            del top_indices
            del retrieval_result

        self._last_query_embeddings_ = None

        return self._apply_v8_template_to_scores(
            v7_scores,
            frame
        )


    def __getstate__(self):
        state = super().__getstate__()
        state["_last_query_embeddings_"] = None
        return state


SEARCH_ACTIONS = [
    "list_directory",
    "read_file",
    "grep_search",
    "glob_pattern",
    "web_search"
]


def _build_search_specialist_pipeline():
    feature_transformer = ColumnTransformer(
        transformers=[
            (
                "prompt_word",
                TfidfVectorizer(
                    analyzer="word",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 3),
                    min_df=2,
                    max_df=0.995,
                    max_features=50000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_prompt_text"
            ),
            (
                "prompt_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_df=0.995,
                    max_features=40000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_prompt_text"
            ),
            (
                "recent_user_word",
                TfidfVectorizer(
                    analyzer="word",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.995,
                    max_features=22000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_recent_user_text"
            ),
            (
                "history_word",
                TfidfVectorizer(
                    analyzer="word",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.995,
                    max_features=26000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_recent_history_text"
            ),
            (
                "args_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_df=0.995,
                    max_features=18000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_last_args_text"
            ),
            (
                "result_word",
                TfidfVectorizer(
                    analyzer="word",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.995,
                    max_features=14000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_last_result_text"
            ),
            (
                "files_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(2, 5),
                    min_df=2,
                    max_df=0.995,
                    max_features=14000,
                    sublinear_tf=True,
                    dtype=np.float32
                ),
                "candidate_files_text"
            ),
            (
                "meta_onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    dtype=np.float32
                ),
                META_COLUMNS
            )
        ],
        transformer_weights={
            "prompt_word": 1.80,
            "prompt_char": 1.65,
            "recent_user_word": 0.85,
            "history_word": 0.70,
            "args_char": 0.95,
            "result_word": 0.75,
            "files_char": 1.00,
            "meta_onehot": 1.20
        },
        sparse_threshold=1.0,
        remainder="drop"
    )

    return Pipeline([
        ("features", feature_transformer),
        (
            "clf",
            LinearSVC(
                C=1.25,
                class_weight="balanced",
                max_iter=6000
            )
        )
    ])


class V10SearchSpecialistEnsembleClassifier(
    V9RetrievalMemoryEnsembleClassifier
):

    def __init__(
        self,
        model_name,
        revision,
        semantic_blend_weight=0.25,
        transition_blend_weight=0.30,
        rule_blend_weight=0.00,
        template_mode="score",
        template_blend_weight=0.25,
        template_min_support=3,
        template_min_purity=0.85,
        template_override_margin=None,
        template_table_min_support=2,
        retrieval_k=9,
        retrieval_min_similarity=0.92,
        retrieval_min_purity=0.50,
        retrieval_blend_weight=0.35,
        retrieval_search_batch_size=512,
        retrieval_max_per_class=2000,
        search_actions=None,
        specialist_enabled=False,
        specialist_pair_min_support=50,
        specialist_pair_min_gain=0.05,
        specialist_base_margin_max=float("inf"),
        specialist_margin_min=0.0,
        specialist_allowed_pairs=None,
        transition_alpha=12.0,
        transition_component_weights=None,
        num_train_epochs=2,
        max_length=192,
        train_batch_size=8,
        inference_batch_size=32,
        gradient_accumulation_steps=6,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.06,
        max_grad_norm=1.0,
        random_state=42,
        release_after_predict=True
    ):
        super().__init__(
            model_name=model_name,
            revision=revision,
            semantic_blend_weight=semantic_blend_weight,
            transition_blend_weight=transition_blend_weight,
            rule_blend_weight=rule_blend_weight,
            template_mode=template_mode,
            template_blend_weight=template_blend_weight,
            template_min_support=template_min_support,
            template_min_purity=template_min_purity,
            template_override_margin=template_override_margin,
            template_table_min_support=template_table_min_support,
            retrieval_k=retrieval_k,
            retrieval_min_similarity=retrieval_min_similarity,
            retrieval_min_purity=retrieval_min_purity,
            retrieval_blend_weight=retrieval_blend_weight,
            retrieval_search_batch_size=retrieval_search_batch_size,
            retrieval_max_per_class=retrieval_max_per_class,
            transition_alpha=transition_alpha,
            transition_component_weights=transition_component_weights,
            num_train_epochs=num_train_epochs,
            max_length=max_length,
            train_batch_size=train_batch_size,
            inference_batch_size=inference_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            warmup_ratio=warmup_ratio,
            max_grad_norm=max_grad_norm,
            random_state=random_state,
            release_after_predict=release_after_predict
        )

        self.search_actions = tuple(
            search_actions
            if search_actions is not None
            else SEARCH_ACTIONS
        )
        self.specialist_enabled = bool(
            specialist_enabled
        )
        self.specialist_pair_min_support = int(
            specialist_pair_min_support
        )
        self.specialist_pair_min_gain = float(
            specialist_pair_min_gain
        )
        self.specialist_base_margin_max = float(
            specialist_base_margin_max
        )
        self.specialist_margin_min = float(
            specialist_margin_min
        )
        self.specialist_allowed_pairs = [
            (str(pair[0]), str(pair[1]))
            for pair in (
                specialist_allowed_pairs
                if specialist_allowed_pairs is not None
                else []
            )
        ]


    @staticmethod
    def _top_margin(scores):
        score_array = np.asarray(
            scores,
            dtype=np.float32
        )

        if (
            score_array.ndim != 2
            or score_array.shape[1] < 2
        ):
            return np.zeros(
                len(score_array),
                dtype=np.float32
            )

        top_two = np.partition(
            score_array,
            kth=score_array.shape[1] - 2,
            axis=1
        )[:, -2:]

        return (
            np.max(top_two, axis=1)
            - np.min(top_two, axis=1)
        ).astype(np.float32, copy=False)


    @staticmethod
    def _quantile_values(
        values,
        quantiles,
        include_infinity=False,
        include_zero=False
    ):
        clean_values = np.asarray(
            values,
            dtype=np.float64
        )
        clean_values = clean_values[
            np.isfinite(clean_values)
        ]

        candidates = []

        if include_zero:
            candidates.append(0.0)

        if len(clean_values) > 0:
            for quantile in quantiles:
                candidates.append(
                    float(
                        np.quantile(
                            clean_values,
                            float(quantile)
                        )
                    )
                )

        if include_infinity:
            candidates.append(float("inf"))

        unique_candidates = []
        for candidate in candidates:
            if not any(
                (
                    math.isinf(candidate)
                    and math.isinf(existing)
                )
                or abs(candidate - existing) < 1e-12
                for existing in unique_candidates
            ):
                unique_candidates.append(candidate)

        return unique_candidates


    def _fit_search_specialist(
        self,
        frame,
        y
    ):
        labels = np.asarray(
            pd.Series(y).astype(str)
        )
        search_mask = np.isin(
            labels,
            np.asarray(self.search_actions)
        )
        search_indices = np.where(
            search_mask
        )[0]

        if len(search_indices) == 0:
            raise ValueError(
                "검색 action specialist 학습 행이 없습니다."
            )

        search_labels = labels[
            search_indices
        ]
        missing_actions = [
            action_name
            for action_name in self.search_actions
            if action_name not in set(search_labels.tolist())
        ]
        if len(missing_actions) > 0:
            raise ValueError(
                "검색 specialist 학습 라벨 누락: "
                + str(missing_actions)
            )

        self.search_specialist_ = (
            _build_search_specialist_pipeline()
        )
        self.search_specialist_.fit(
            frame.iloc[search_indices],
            search_labels
        )
        self.search_specialist_classes_ = np.asarray(
            self.search_specialist_.named_steps[
                "clf"
            ].classes_
        ).astype(str)
        self.search_specialist_train_rows_ = int(
            len(search_indices)
        )

        print(
            "검색 action specialist 학습 완료:",
            self.search_specialist_train_rows_,
            "건 | classes=",
            self.search_specialist_classes_.tolist()
        )

        return self


    def _specialist_decision_scores(
        self,
        frame
    ):
        raw_scores = np.asarray(
            self.search_specialist_.decision_function(
                frame
            ),
            dtype=np.float32
        )

        if raw_scores.ndim == 1:
            raw_scores = np.column_stack(
                [
                    -raw_scores,
                    raw_scores
                ]
            ).astype(np.float32)

        aligned_scores = np.full(
            (
                len(frame),
                len(self.search_actions)
            ),
            -1e9,
            dtype=np.float32
        )
        action_to_index = {
            action_name: index
            for index, action_name
            in enumerate(self.search_actions)
        }

        for source_index, class_name in enumerate(
            self.search_specialist_classes_
        ):
            target_index = action_to_index.get(
                str(class_name)
            )
            if target_index is not None:
                aligned_scores[:, target_index] = (
                    raw_scores[:, source_index]
                )

        return aligned_scores


    def _predict_v9_scores_and_labels(
        self,
        frame
    ):
        (
            base_scores,
            finetuned_scores,
            transition_scores,
            rule_scores
        ) = self.decision_function_components(
            frame
        )

        v9_scores = (
            base_scores
            + float(self.semantic_blend_weight)
            * finetuned_scores
            + float(self.transition_blend_weight)
            * transition_scores
            + float(self.rule_blend_weight)
            * rule_scores
        )

        if self.retrieval_blend_weight > 0.0:
            query_embeddings = getattr(
                self,
                "_last_query_embeddings_",
                None
            )
            if query_embeddings is None:
                query_embeddings = (
                    self._encode_retrieval_embeddings(
                        frame
                    )
                )

            top_similarities, top_indices = (
                self._retrieval_topk(
                    query_embeddings,
                    max_k=self.retrieval_k
                )
            )
            retrieval_result = (
                self._retrieval_scores_from_topk(
                    top_similarities=top_similarities,
                    top_indices=top_indices,
                    k=self.retrieval_k,
                    min_similarity=(
                        self.retrieval_min_similarity
                    ),
                    min_purity=(
                        self.retrieval_min_purity
                    )
                )
            )
            v9_scores = (
                v9_scores
                + float(
                    self.retrieval_blend_weight
                )
                * retrieval_result["scores"]
            )

            del top_similarities
            del top_indices
            del retrieval_result

        self._last_query_embeddings_ = None

        v9_predictions = (
            self._apply_v8_template_to_scores(
                v9_scores,
                frame
            )
        )

        return (
            np.asarray(
                v9_scores,
                dtype=np.float32
            ),
            np.asarray(
                v9_predictions
            ).astype(str)
        )


    def _apply_specialist_gate(
        self,
        v9_predictions,
        v9_scores,
        specialist_scores,
        allowed_pairs=None,
        base_margin_max=None,
        specialist_margin_min=None
    ):
        base_predictions = np.asarray(
            v9_predictions
        ).astype(str)
        specialist_indices = np.argmax(
            specialist_scores,
            axis=1
        )
        specialist_predictions = np.asarray(
            self.search_actions
        )[specialist_indices].astype(str)

        base_margins = self._top_margin(
            v9_scores
        )
        specialist_margins = self._top_margin(
            specialist_scores
        )

        if allowed_pairs is None:
            allowed_pairs = (
                self.specialist_allowed_pairs
            )
        pair_set = {
            (str(pair[0]), str(pair[1]))
            for pair in allowed_pairs
        }

        if base_margin_max is None:
            base_margin_max = (
                self.specialist_base_margin_max
            )
        if specialist_margin_min is None:
            specialist_margin_min = (
                self.specialist_margin_min
            )

        base_is_search = np.isin(
            base_predictions,
            np.asarray(self.search_actions)
        )
        disagrees = (
            base_predictions
            != specialist_predictions
        )
        pair_allowed = np.asarray(
            [
                (base_label, specialist_label)
                in pair_set
                for base_label, specialist_label
                in zip(
                    base_predictions,
                    specialist_predictions
                )
            ],
            dtype=bool
        )

        override_mask = (
            base_is_search
            & disagrees
            & pair_allowed
            & (
                base_margins
                <= float(base_margin_max)
            )
            & (
                specialist_margins
                >= float(specialist_margin_min)
            )
        )

        predictions = base_predictions.copy()
        predictions[
            override_mask
        ] = specialist_predictions[
            override_mask
        ]

        return {
            "predictions": predictions,
            "override_mask": override_mask,
            "specialist_predictions": (
                specialist_predictions
            ),
            "base_margins": base_margins,
            "specialist_margins": (
                specialist_margins
            )
        }


    def _build_pair_stats(
        self,
        valid_y,
        v9_predictions,
        specialist_predictions
    ):
        truth = np.asarray(
            pd.Series(valid_y).astype(str)
        )
        base_predictions = np.asarray(
            v9_predictions
        ).astype(str)
        specialist_predictions = np.asarray(
            specialist_predictions
        ).astype(str)

        eligible_mask = (
            np.isin(
                base_predictions,
                np.asarray(self.search_actions)
            )
            & (
                base_predictions
                != specialist_predictions
            )
        )

        rows = []
        for base_action in self.search_actions:
            for specialist_action in self.search_actions:
                if base_action == specialist_action:
                    continue

                pair_mask = (
                    eligible_mask
                    & (base_predictions == base_action)
                    & (
                        specialist_predictions
                        == specialist_action
                    )
                )
                support = int(
                    pair_mask.sum()
                )
                if support == 0:
                    continue

                base_accuracy = float(
                    accuracy_score(
                        truth[pair_mask],
                        base_predictions[pair_mask]
                    )
                )
                specialist_accuracy = float(
                    accuracy_score(
                        truth[pair_mask],
                        specialist_predictions[pair_mask]
                    )
                )

                rows.append({
                    "base_action": base_action,
                    "specialist_action": (
                        specialist_action
                    ),
                    "support": support,
                    "base_accuracy": base_accuracy,
                    "specialist_accuracy": (
                        specialist_accuracy
                    ),
                    "accuracy_gain": (
                        specialist_accuracy
                        - base_accuracy
                    )
                })

        if len(rows) == 0:
            return pd.DataFrame(
                columns=[
                    "base_action",
                    "specialist_action",
                    "support",
                    "base_accuracy",
                    "specialist_accuracy",
                    "accuracy_gain"
                ]
            )

        return (
            pd.DataFrame(rows)
            .sort_values(
                [
                    "accuracy_gain",
                    "support"
                ],
                ascending=[
                    False,
                    False
                ]
            )
            .reset_index(drop=True)
        )


    def fit_with_validation(
        self,
        train_frame,
        train_y,
        valid_frame,
        valid_y,
        blend_candidates,
        transition_blend_candidates,
        rule_blend_candidates,
        template_min_support_candidates,
        template_min_purity_candidates,
        template_blend_candidates,
        template_override_margin_candidates,
        retrieval_k_candidates,
        retrieval_min_similarity_candidates,
        retrieval_min_purity_candidates,
        retrieval_blend_candidates,
        specialist_pair_min_support_candidates,
        specialist_pair_min_gain_candidates,
        specialist_base_margin_quantiles,
        specialist_margin_quantiles,
        template_min_matched_rows=50,
        retrieval_min_matched_rows=100,
        specialist_min_override_rows=25
    ):
        super().fit_with_validation(
            train_frame=train_frame,
            train_y=train_y,
            valid_frame=valid_frame,
            valid_y=valid_y,
            blend_candidates=blend_candidates,
            transition_blend_candidates=(
                transition_blend_candidates
            ),
            rule_blend_candidates=(
                rule_blend_candidates
            ),
            template_min_support_candidates=(
                template_min_support_candidates
            ),
            template_min_purity_candidates=(
                template_min_purity_candidates
            ),
            template_blend_candidates=(
                template_blend_candidates
            ),
            template_override_margin_candidates=(
                template_override_margin_candidates
            ),
            retrieval_k_candidates=(
                retrieval_k_candidates
            ),
            retrieval_min_similarity_candidates=(
                retrieval_min_similarity_candidates
            ),
            retrieval_min_purity_candidates=(
                retrieval_min_purity_candidates
            ),
            retrieval_blend_candidates=(
                retrieval_blend_candidates
            ),
            template_min_matched_rows=(
                template_min_matched_rows
            ),
            retrieval_min_matched_rows=(
                retrieval_min_matched_rows
            )
        )

        valid_truth = np.asarray(
            pd.Series(valid_y).astype(str)
        )
        v9_predictions = np.asarray(
            self.validation_retrieval_best_predictions_
        ).astype(str)
        self.validation_v9_control_predictions_ = (
            v9_predictions.copy()
        )
        self.validation_v9_control_f1_ = float(
            f1_score(
                valid_truth,
                v9_predictions,
                average="macro"
            )
        )
        self.validation_v9_control_accuracy_ = float(
            accuracy_score(
                valid_truth,
                v9_predictions
            )
        )

        v9_scores = np.asarray(
            self.validation_v7_control_scores_,
            dtype=np.float32
        ).copy()
        if (
            self.retrieval_blend_weight > 0.0
            and self.validation_retrieval_best_result_
            is not None
        ):
            v9_scores += (
                float(
                    self.retrieval_blend_weight
                )
                * np.asarray(
                    self.validation_retrieval_best_result_[
                        "scores"
                    ],
                    dtype=np.float32
                )
            )
        self.validation_v9_control_scores_ = (
            v9_scores.copy()
        )

        print("=" * 80)
        print("v10 검색 action specialist 학습")
        print("=" * 80)

        self._fit_search_specialist(
            train_frame,
            train_y
        )
        specialist_scores = (
            self._specialist_decision_scores(
                valid_frame
            )
        )
        specialist_indices = np.argmax(
            specialist_scores,
            axis=1
        )
        specialist_predictions = np.asarray(
            self.search_actions
        )[specialist_indices].astype(str)

        pair_stats_df = self._build_pair_stats(
            valid_y=valid_truth,
            v9_predictions=v9_predictions,
            specialist_predictions=(
                specialist_predictions
            )
        )
        self.validation_specialist_pair_stats_ = (
            pair_stats_df.copy()
        )

        base_margins = self._top_margin(
            v9_scores
        )
        specialist_margins = self._top_margin(
            specialist_scores
        )
        disagreement_mask = (
            np.isin(
                v9_predictions,
                np.asarray(self.search_actions)
            )
            & (
                v9_predictions
                != specialist_predictions
            )
        )

        base_margin_candidates = (
            self._quantile_values(
                base_margins[
                    disagreement_mask
                ],
                specialist_base_margin_quantiles,
                include_infinity=True
            )
        )
        specialist_margin_candidates = (
            self._quantile_values(
                specialist_margins[
                    disagreement_mask
                ],
                specialist_margin_quantiles,
                include_zero=True
            )
        )

        baseline_record = {
            "specialist_enabled": False,
            "pair_min_support": 0,
            "pair_min_gain": 0.0,
            "base_margin_max": float("inf"),
            "specialist_margin_min": 0.0,
            "allowed_pair_count": 0,
            "allowed_pairs": [],
            "override_rows": 0,
            "override_coverage": 0.0,
            "v9_override_accuracy": np.nan,
            "specialist_override_accuracy": np.nan,
            "macro_f1": self.validation_v9_control_f1_,
            "accuracy": (
                self.validation_v9_control_accuracy_
            )
        }

        search_rows = [
            baseline_record.copy()
        ]
        best_record = (
            baseline_record.copy()
        )
        best_predictions = (
            v9_predictions.copy()
        )
        best_details = None

        for min_support in (
            specialist_pair_min_support_candidates
        ):
            for min_gain in (
                specialist_pair_min_gain_candidates
            ):
                allowed_pair_rows = (
                    pair_stats_df[
                        (
                            pair_stats_df["support"]
                            >= int(min_support)
                        )
                        & (
                            pair_stats_df[
                                "accuracy_gain"
                            ]
                            >= float(min_gain)
                        )
                    ]
                    if len(pair_stats_df) > 0
                    else pair_stats_df
                )

                allowed_pairs = [
                    (
                        str(row["base_action"]),
                        str(
                            row[
                                "specialist_action"
                            ]
                        )
                    )
                    for _, row
                    in allowed_pair_rows.iterrows()
                ]

                if len(allowed_pairs) == 0:
                    continue

                for base_margin_max in (
                    base_margin_candidates
                ):
                    for specialist_margin_min in (
                        specialist_margin_candidates
                    ):
                        details = (
                            self._apply_specialist_gate(
                                v9_predictions=(
                                    v9_predictions
                                ),
                                v9_scores=v9_scores,
                                specialist_scores=(
                                    specialist_scores
                                ),
                                allowed_pairs=(
                                    allowed_pairs
                                ),
                                base_margin_max=(
                                    base_margin_max
                                ),
                                specialist_margin_min=(
                                    specialist_margin_min
                                )
                            )
                        )
                        override_mask = details[
                            "override_mask"
                        ]
                        override_rows = int(
                            override_mask.sum()
                        )
                        if override_rows < int(
                            specialist_min_override_rows
                        ):
                            continue

                        predictions = details[
                            "predictions"
                        ]
                        macro_f1 = float(
                            f1_score(
                                valid_truth,
                                predictions,
                                average="macro"
                            )
                        )
                        accuracy = float(
                            accuracy_score(
                                valid_truth,
                                predictions
                            )
                        )
                        v9_override_accuracy = float(
                            accuracy_score(
                                valid_truth[
                                    override_mask
                                ],
                                v9_predictions[
                                    override_mask
                                ]
                            )
                        )
                        specialist_override_accuracy = float(
                            accuracy_score(
                                valid_truth[
                                    override_mask
                                ],
                                details[
                                    "specialist_predictions"
                                ][
                                    override_mask
                                ]
                            )
                        )

                        record = {
                            "specialist_enabled": True,
                            "pair_min_support": int(
                                min_support
                            ),
                            "pair_min_gain": float(
                                min_gain
                            ),
                            "base_margin_max": float(
                                base_margin_max
                            ),
                            "specialist_margin_min": float(
                                specialist_margin_min
                            ),
                            "allowed_pair_count": int(
                                len(allowed_pairs)
                            ),
                            "allowed_pairs": list(
                                allowed_pairs
                            ),
                            "override_rows": (
                                override_rows
                            ),
                            "override_coverage": float(
                                override_rows
                                / len(valid_frame)
                            ),
                            "v9_override_accuracy": (
                                v9_override_accuracy
                            ),
                            "specialist_override_accuracy": (
                                specialist_override_accuracy
                            ),
                            "macro_f1": macro_f1,
                            "accuracy": accuracy
                        }
                        search_rows.append(record)

                        record_key = (
                            macro_f1,
                            accuracy,
                            (
                                specialist_override_accuracy
                                - v9_override_accuracy
                            ),
                            -override_rows,
                            float(min_gain),
                            int(min_support),
                            float(
                                specialist_margin_min
                            )
                        )
                        best_key = (
                            best_record["macro_f1"],
                            best_record["accuracy"],
                            (
                                -1.0
                                if pd.isna(
                                    best_record[
                                        "specialist_override_accuracy"
                                    ]
                                )
                                else (
                                    best_record[
                                        "specialist_override_accuracy"
                                    ]
                                    - best_record[
                                        "v9_override_accuracy"
                                    ]
                                )
                            ),
                            -best_record[
                                "override_rows"
                            ],
                            float(
                                best_record[
                                    "pair_min_gain"
                                ]
                            ),
                            int(
                                best_record[
                                    "pair_min_support"
                                ]
                            ),
                            float(
                                best_record[
                                    "specialist_margin_min"
                                ]
                            )
                        )

                        if record_key > best_key:
                            best_record = {
                                key: (
                                    value.copy()
                                    if hasattr(
                                        value,
                                        "copy"
                                    )
                                    else value
                                )
                                for key, value
                                in record.items()
                            }
                            best_predictions = (
                                predictions.copy()
                            )
                            best_details = {
                                key: (
                                    value.copy()
                                    if hasattr(
                                        value,
                                        "copy"
                                    )
                                    else value
                                )
                                for key, value
                                in details.items()
                            }

        self.specialist_enabled = bool(
            best_record[
                "specialist_enabled"
            ]
        )
        self.specialist_pair_min_support = int(
            best_record[
                "pair_min_support"
            ]
        )
        self.specialist_pair_min_gain = float(
            best_record[
                "pair_min_gain"
            ]
        )
        self.specialist_base_margin_max = float(
            best_record[
                "base_margin_max"
            ]
        )
        self.specialist_margin_min = float(
            best_record[
                "specialist_margin_min"
            ]
        )
        self.specialist_allowed_pairs = [
            (str(pair[0]), str(pair[1]))
            for pair in best_record[
                "allowed_pairs"
            ]
        ]

        self.validation_specialist_search_history_ = (
            pd.DataFrame(search_rows)
            .sort_values(
                [
                    "macro_f1",
                    "accuracy",
                    "specialist_override_accuracy",
                    "override_rows"
                ],
                ascending=[
                    False,
                    False,
                    False,
                    True
                ],
                na_position="last"
            )
            .reset_index(drop=True)
        )
        self.validation_specialist_best_record_ = (
            best_record.copy()
        )
        self.validation_specialist_best_predictions_ = (
            best_predictions.copy()
        )
        self.validation_specialist_best_details_ = (
            best_details
        )
        self.validation_specialist_scores_ = (
            specialist_scores.astype(
                np.float32,
                copy=False
            )
        )
        self.validation_specialist_predictions_ = (
            specialist_predictions.copy()
        )

        return self


    def fit(
        self,
        frame,
        y
    ):
        super().fit(
            frame,
            y
        )
        self._fit_search_specialist(
            frame,
            y
        )
        return self


    def predict(
        self,
        frame
    ):
        (
            v9_scores,
            v9_predictions
        ) = self._predict_v9_scores_and_labels(
            frame
        )

        if (
            not self.specialist_enabled
            or len(
                self.specialist_allowed_pairs
            ) == 0
        ):
            return v9_predictions

        specialist_scores = (
            self._specialist_decision_scores(
                frame
            )
        )
        details = self._apply_specialist_gate(
            v9_predictions=v9_predictions,
            v9_scores=v9_scores,
            specialist_scores=specialist_scores
        )
        return details[
            "predictions"
        ]


    def __getstate__(
        self
    ):
        state = super().__getstate__()
        return state





def _v12_row_normalize(scores):
    scores = np.asarray(
        scores,
        dtype=np.float32
    )
    row_mean = scores.mean(
        axis=1,
        keepdims=True
    )
    row_std = scores.std(
        axis=1,
        keepdims=True
    )
    return (
        scores - row_mean
    ) / np.maximum(
        row_std,
        1e-6
    )


def _v12_score_margin(scores):
    scores = np.asarray(
        scores,
        dtype=np.float32
    )
    top_two = np.partition(
        scores,
        kth=scores.shape[1] - 2,
        axis=1
    )[:, -2:]
    return (
        top_two.max(axis=1)
        - top_two.min(axis=1)
    ).astype(np.float32)


def _v12_softmax_entropy(scores):
    scores = _v12_row_normalize(
        scores
    )
    scores = scores - scores.max(
        axis=1,
        keepdims=True
    )
    exp_scores = np.exp(
        scores
    )
    probabilities = (
        exp_scores
        / np.maximum(
            exp_scores.sum(
                axis=1,
                keepdims=True
            ),
            1e-8
        )
    )
    return (
        -np.sum(
            probabilities
            * np.log(
                np.maximum(
                    probabilities,
                    1e-8
                )
            ),
            axis=1
        )
    ).astype(np.float32)


def _v12_label_indices(
    predictions,
    class_names
):
    mapping = {
        str(class_name): index
        for index, class_name
        in enumerate(class_names)
    }
    return np.asarray([
        mapping[
            str(prediction)
        ]
        for prediction in predictions
    ], dtype=np.int64)


def _v12_build_router_features(
    v9_scores,
    v11_scores,
    v11_semantic_scores,
    class_names,
    v9_predictions,
    v11_predictions,
    feature_set
):
    class_names = np.asarray(
        class_names
    ).astype(str)
    v9_predictions = np.asarray(
        v9_predictions
    ).astype(str)
    v11_predictions = np.asarray(
        v11_predictions
    ).astype(str)

    z9 = _v12_row_normalize(
        v9_scores
    )
    z11 = _v12_row_normalize(
        v11_scores
    )
    z_semantic = _v12_row_normalize(
        v11_semantic_scores
    )

    v9_indices = _v12_label_indices(
        v9_predictions,
        class_names
    )
    v11_indices = _v12_label_indices(
        v11_predictions,
        class_names
    )
    row_indices = np.arange(
        len(v9_predictions)
    )

    compact = np.column_stack([
        _v12_score_margin(z9),
        _v12_score_margin(z11),
        _v12_softmax_entropy(z9),
        _v12_softmax_entropy(z11),
        z9.max(axis=1),
        z11.max(axis=1),
        z9[row_indices, v9_indices],
        z11[row_indices, v9_indices],
        z9[row_indices, v11_indices],
        z11[row_indices, v11_indices],
        (
            z9[row_indices, v9_indices]
            - z11[row_indices, v9_indices]
        ),
        (
            z11[row_indices, v11_indices]
            - z9[row_indices, v11_indices]
        ),
        (
            v9_predictions
            == v11_predictions
        ).astype(np.float32),
    ]).astype(np.float32)

    feature_blocks = [
        z9,
        z11,
        z11 - z9,
        compact,
    ]

    if feature_set == "pair_semantic":
        class_count = len(
            class_names
        )
        pair_onehot = np.zeros(
            (
                len(v9_predictions),
                class_count * class_count
            ),
            dtype=np.float32
        )
        pair_columns = (
            v9_indices * class_count
            + v11_indices
        )
        pair_onehot[
            row_indices,
            pair_columns
        ] = 1.0
        feature_blocks.extend([
            z_semantic,
            pair_onehot,
        ])
    elif feature_set != "compact":
        raise ValueError(
            "지원하지 않는 feature_set: "
            + str(feature_set)
        )

    return np.hstack(
        feature_blocks
    ).astype(np.float32)


class V12DualModelDisagreementRouterClassifier(
    BaseEstimator,
    ClassifierMixin
):
    def __init__(
        self,
        v9_model,
        v11_model,
        router_model,
        router_threshold,
        router_feature_set
    ):
        self.v9_model = v9_model
        self.v11_model = v11_model
        self.router_model = router_model
        self.router_threshold = float(
            router_threshold
        )
        self.router_feature_set = str(
            router_feature_set
        )
        self.classes_ = np.asarray(
            self.v11_model.classes_
        ).astype(str)

        if not np.array_equal(
            np.asarray(
                self.v9_model.classes_
            ).astype(str),
            self.classes_
        ):
            raise ValueError(
                "v9와 v11 class 순서가 다릅니다."
            )


    @staticmethod
    def _compute_model_outputs(
        model,
        frame
    ):
        (
            sparse_scores,
            semantic_scores,
            transition_scores,
            rule_scores
        ) = model.decision_function_components(
            frame
        )

        combined_scores = (
            np.asarray(
                sparse_scores,
                dtype=np.float32
            )
            + float(
                model.semantic_blend_weight
            )
            * np.asarray(
                semantic_scores,
                dtype=np.float32
            )
            + float(
                model.transition_blend_weight
            )
            * np.asarray(
                transition_scores,
                dtype=np.float32
            )
            + float(
                model.rule_blend_weight
            )
            * np.asarray(
                rule_scores,
                dtype=np.float32
            )
        )

        if float(
            model.retrieval_blend_weight
        ) > 0.0:
            query_embeddings = getattr(
                model,
                "_last_query_embeddings_",
                None
            )
            if query_embeddings is None:
                query_embeddings = (
                    model
                    ._encode_retrieval_embeddings(
                        frame
                    )
                )

            (
                top_similarities,
                top_indices
            ) = model._retrieval_topk(
                query_embeddings,
                max_k=model.retrieval_k
            )
            retrieval_result = (
                model
                ._retrieval_scores_from_topk(
                    top_similarities=(
                        top_similarities
                    ),
                    top_indices=top_indices,
                    k=model.retrieval_k,
                    min_similarity=(
                        model
                        .retrieval_min_similarity
                    ),
                    min_purity=(
                        model
                        .retrieval_min_purity
                    )
                )
            )
            combined_scores = (
                combined_scores
                + float(
                    model.retrieval_blend_weight
                )
                * np.asarray(
                    retrieval_result[
                        "scores"
                    ],
                    dtype=np.float32
                )
            )

            del top_similarities
            del top_indices
            del retrieval_result

        model._last_query_embeddings_ = None

        predictions = (
            model
            ._apply_v8_template_to_scores(
                combined_scores,
                frame
            )
        )

        return (
            np.asarray(
                combined_scores,
                dtype=np.float32
            ),
            np.asarray(
                semantic_scores,
                dtype=np.float32
            ),
            np.asarray(
                predictions
            ).astype(str)
        )


    def predict(self, frame):
        (
            v9_scores,
            _,
            v9_predictions
        ) = self._compute_model_outputs(
            self.v9_model,
            frame
        )
        (
            v11_scores,
            v11_semantic_scores,
            v11_predictions
        ) = self._compute_model_outputs(
            self.v11_model,
            frame
        )

        final_predictions = (
            v11_predictions.copy()
        )
        disagreement_mask = (
            v9_predictions
            != v11_predictions
        )

        if disagreement_mask.any():
            features = (
                _v12_build_router_features(
                    v9_scores=v9_scores,
                    v11_scores=v11_scores,
                    v11_semantic_scores=(
                        v11_semantic_scores
                    ),
                    class_names=self.classes_,
                    v9_predictions=(
                        v9_predictions
                    ),
                    v11_predictions=(
                        v11_predictions
                    ),
                    feature_set=(
                        self.router_feature_set
                    )
                )
            )
            probabilities = (
                self.router_model
                .predict_proba(
                    features
                )
            )
            class_to_column = {
                int(value): index
                for index, value
                in enumerate(
                    self.router_model.classes_
                )
            }
            choose_v9_probability = (
                probabilities[
                    :,
                    class_to_column[1]
                ]
            )
            choose_v9_mask = (
                disagreement_mask
                & (
                    choose_v9_probability
                    >= float(
                        self.router_threshold
                    )
                )
            )
            final_predictions[
                choose_v9_mask
            ] = v9_predictions[
                choose_v9_mask
            ]

        return final_predictions


    def fit(self, frame, y=None):
        return self


    def __getstate__(self):
        state = self.__dict__.copy()
        for model_key in [
            "v9_model",
            "v11_model",
        ]:
            model = state.get(
                model_key
            )
            if hasattr(
                model,
                "_last_query_embeddings_"
            ):
                model._last_query_embeddings_ = None
        return state




V13_SEARCH_ACTIONS = np.asarray([
    "list_directory",
    "read_file",
    "grep_search",
    "glob_pattern",
    "web_search",
]).astype(str)


def _v13_row_normalize(scores):
    scores = np.asarray(
        scores,
        dtype=np.float32
    )
    row_mean = scores.mean(
        axis=1,
        keepdims=True
    )
    row_std = scores.std(
        axis=1,
        keepdims=True
    )
    return (
        scores - row_mean
    ) / np.maximum(
        row_std,
        1e-6
    )


def _v13_search_indices(
    class_names
):
    class_to_index = {
        str(value): index
        for index, value
        in enumerate(
            np.asarray(
                class_names
            ).astype(str)
        )
    }
    return np.asarray([
        class_to_index[
            action
        ]
        for action in (
            V13_SEARCH_ACTIONS
        )
    ], dtype=np.int64)


def _v13_score_margin(
    scores
):
    scores = np.asarray(
        scores,
        dtype=np.float32
    )
    if scores.shape[1] < 2:
        return np.zeros(
            len(scores),
            dtype=np.float32
        )
    top_two = np.partition(
        scores,
        kth=scores.shape[1] - 2,
        axis=1
    )[:, -2:]
    return (
        top_two.max(axis=1)
        - top_two.min(axis=1)
    ).astype(np.float32)


def _v13_build_view_texts(
    frame
):
    prompt_view = (
        "current request: "
        + frame[
            "current_prompt"
        ].fillna("").astype(str).str.slice(
            0,
            2200
        )
        + " | prompt hints: "
        + frame[
            "prompt_hint_signature"
        ].fillna("").astype(str)
        + " | language: "
        + frame[
            "language_pref"
        ].fillna("unknown").astype(str)
        + " | dominant language: "
        + frame[
            "dominant_lang"
        ].fillna("unknown").astype(str)
    )

    history_view = (
        "recent user context: "
        + frame[
            "candidate_recent_user_text"
        ].fillna("").astype(str).str.slice(
            0,
            1200
        )
        + " | action sequence: "
        + frame[
            "candidate_action_sequence_text"
        ].fillna("").astype(str).str.slice(
            0,
            1000
        )
        + " | recent history: "
        + frame[
            "candidate_recent_history_text"
        ].fillna("").astype(str).str.slice(
            0,
            1800
        )
    )

    state_view = (
        "last action: "
        + frame[
            "last_action"
        ].fillna("none").astype(str)
        + " | previous action: "
        + frame[
            "prev_action"
        ].fillna("none").astype(str)
        + " | last action args: "
        + frame[
            "candidate_last_args_text"
        ].fillna("").astype(str).str.slice(
            0,
            900
        )
        + " | last action result: "
        + frame[
            "candidate_last_result_text"
        ].fillna("").astype(str).str.slice(
            0,
            1000
        )
        + " | open files: "
        + frame[
            "candidate_files_text"
        ].fillna("").astype(str).str.slice(
            0,
            700
        )
        + " | workspace: "
        + frame[
            "dominant_lang"
        ].fillna("unknown").astype(str)
        + " "
        + frame[
            "last_ci_status"
        ].fillna("unknown").astype(str)
        + " "
        + frame[
            "git_dirty"
        ].fillna("unknown").astype(str)
    )

    return {
        "prompt": prompt_view.tolist(),
        "history": history_view.tolist(),
        "state": state_view.tolist(),
    }


def _v13_structured_features(
    frame
):
    prompt_values = (
        frame[
            "current_prompt"
        ]
        .fillna("")
        .astype(str)
        .tolist()
    )
    last_actions = (
        frame[
            "last_action"
        ]
        .fillna("none")
        .astype(str)
        .tolist()
    )
    result_types = (
        frame[
            "last_result_type"
        ]
        .fillna("result_none")
        .astype(str)
        .tolist()
    )
    history_lengths = (
        pd.to_numeric(
            frame[
                "history_len"
            ],
            errors="coerce"
        )
        .fillna(0)
        .to_numpy(
            dtype=np.float32
        )
    )
    open_file_counts = (
        pd.to_numeric(
            frame[
                "open_files_count"
            ],
            errors="coerce"
        )
        .fillna(0)
        .to_numpy(
            dtype=np.float32
        )
    )
    turn_indices = (
        pd.to_numeric(
            frame[
                "turn_index"
            ],
            errors="coerce"
        )
        .fillna(0)
        .to_numpy(
            dtype=np.float32
        )
    )

    rows = []
    for row_index, prompt in enumerate(
        prompt_values
    ):
        lower = prompt.lower()
        last_action = last_actions[
            row_index
        ]
        result_type = result_types[
            row_index
        ]

        keyword_features = [
            float(
                bool(
                    re.search(
                        r"\*|\?|\[[^\]]+\]|glob|wildcard",
                        lower
                    )
                )
            ),
            float(
                bool(
                    re.search(
                        r"\bgrep\b|\bsearch\b|\bfind\b|"
                        r"occurrence|match|containing|검색|찾아",
                        lower
                    )
                )
            ),
            float(
                bool(
                    re.search(
                        r"directory|folder|list files|"
                        r"what files|contents of|디렉터리|폴더|목록",
                        lower
                    )
                )
            ),
            float(
                bool(
                    re.search(
                        r"\bread\b|\bopen\b|show me|"
                        r"line \d+|내용|열어|읽어",
                        lower
                    )
                )
            ),
            float(
                bool(
                    re.search(
                        r"https?://|\bweb\b|\bonline\b|"
                        r"internet|browser|웹|인터넷",
                        lower
                    )
                )
            ),
            float(
                bool(
                    re.search(
                        r"(?:^|[\s`'\"])(?:[a-zA-Z0-9_.-]+"
                        r"/)+[a-zA-Z0-9_.-]+",
                        prompt
                    )
                )
            ),
            float(
                bool(
                    re.search(
                        r"\.[a-zA-Z0-9]{1,8}\b",
                        prompt
                    )
                )
            ),
            float(
                bool(
                    re.search(
                        r"function|class|symbol|method|variable|"
                        r"함수|클래스|심볼|메서드|변수",
                        lower
                    )
                )
            ),
        ]

        action_onehot = [
            float(
                last_action
                == action
            )
            for action in (
                V13_SEARCH_ACTIONS
            )
        ]
        action_onehot.append(
            float(
                last_action
                not in set(
                    V13_SEARCH_ACTIONS
                )
            )
        )

        result_categories = [
            "result_found",
            "result_not_found",
            "result_error",
            "result_none",
        ]
        result_onehot = [
            float(
                result_type
                == category
            )
            for category in (
                result_categories
            )
        ]
        result_onehot.append(
            float(
                result_type
                not in set(
                    result_categories
                )
            )
        )

        rows.append(
            keyword_features
            + action_onehot
            + result_onehot
            + [
                float(
                    np.log1p(
                        len(prompt)
                    )
                    / 10.0
                ),
                float(
                    np.log1p(
                        history_lengths[
                            row_index
                        ]
                    )
                    / 5.0
                ),
                float(
                    np.log1p(
                        open_file_counts[
                            row_index
                        ]
                    )
                    / 3.0
                ),
                float(
                    np.log1p(
                        turn_indices[
                            row_index
                        ]
                    )
                    / 5.0
                ),
            ]
        )

    return np.asarray(
        rows,
        dtype=np.float32
    )


def _v13_build_search_features(
    frame,
    base_scores,
    full_semantic_scores,
    prompt_logits,
    history_logits,
    state_logits,
    prompt_embeddings,
    history_embeddings,
    state_embeddings,
    class_names
):
    search_indices = (
        _v13_search_indices(
            class_names
        )
    )

    score_blocks = []
    for scores in [
        base_scores,
        full_semantic_scores,
        prompt_logits,
        history_logits,
        state_logits,
    ]:
        normalized = (
            _v13_row_normalize(
                scores
            )
        )
        score_blocks.append(
            normalized[
                :,
                search_indices
            ]
        )

    prompt_embeddings = np.asarray(
        prompt_embeddings,
        dtype=np.float32
    )
    history_embeddings = np.asarray(
        history_embeddings,
        dtype=np.float32
    )
    state_embeddings = np.asarray(
        state_embeddings,
        dtype=np.float32
    )

    cosine_features = np.column_stack([
        np.sum(
            prompt_embeddings
            * history_embeddings,
            axis=1
        ),
        np.sum(
            prompt_embeddings
            * state_embeddings,
            axis=1
        ),
        np.sum(
            history_embeddings
            * state_embeddings,
            axis=1
        ),
    ]).astype(np.float32)

    structured = (
        _v13_structured_features(
            frame
        )
    )

    return np.hstack(
        score_blocks
        + [
            prompt_embeddings,
            history_embeddings,
            state_embeddings,
            cosine_features,
            structured,
        ]
    ).astype(np.float32)


class V13SharedE5MultiViewSearchClassifier(
    BaseEstimator,
    ClassifierMixin
):
    def __init__(
        self,
        v12_model,
        specialist_model,
        confidence_threshold,
        specialist_margin_threshold,
        base_margin_max
    ):
        self.v12_model = v12_model
        self.specialist_model = (
            specialist_model
        )
        self.confidence_threshold = float(
            confidence_threshold
        )
        self.specialist_margin_threshold = float(
            specialist_margin_threshold
        )
        self.base_margin_max = float(
            base_margin_max
        )
        self.classes_ = np.asarray(
            self.v12_model.classes_
        ).astype(str)

    def _compute_v12_outputs(
        self,
        frame
    ):
        v11_model = (
            self.v12_model.v11_model
        )
        old_release = bool(
            getattr(
                v11_model,
                "release_after_predict",
                True
            )
        )
        v11_model.release_after_predict = (
            False
        )

        (
            v9_scores,
            _,
            v9_predictions
        ) = (
            self.v12_model
            ._compute_model_outputs(
                self.v12_model.v9_model,
                frame
            )
        )
        (
            v11_scores,
            v11_semantic_scores,
            v11_predictions
        ) = (
            self.v12_model
            ._compute_model_outputs(
                v11_model,
                frame
            )
        )

        final_predictions = (
            v11_predictions.copy()
        )
        disagreement_mask = (
            v9_predictions
            != v11_predictions
        )
        choose_v9_mask = np.zeros(
            len(frame),
            dtype=bool
        )

        if disagreement_mask.any():
            router_features = (
                _v12_build_router_features(
                    v9_scores=v9_scores,
                    v11_scores=v11_scores,
                    v11_semantic_scores=(
                        v11_semantic_scores
                    ),
                    class_names=self.classes_,
                    v9_predictions=(
                        v9_predictions
                    ),
                    v11_predictions=(
                        v11_predictions
                    ),
                    feature_set=(
                        self.v12_model
                        .router_feature_set
                    )
                )
            )
            probabilities = (
                self.v12_model
                .router_model
                .predict_proba(
                    router_features
                )
            )
            class_to_column = {
                int(value): index
                for index, value
                in enumerate(
                    self.v12_model
                    .router_model
                    .classes_
                )
            }
            choose_v9_probability = (
                probabilities[
                    :,
                    class_to_column[1]
                ]
            )
            choose_v9_mask = (
                disagreement_mask
                & (
                    choose_v9_probability
                    >= float(
                        self.v12_model
                        .router_threshold
                    )
                )
            )
            final_predictions[
                choose_v9_mask
            ] = v9_predictions[
                choose_v9_mask
            ]

        selected_scores = np.where(
            choose_v9_mask[:, None],
            np.asarray(
                v9_scores,
                dtype=np.float32
            ),
            np.asarray(
                v11_scores,
                dtype=np.float32
            )
        ).astype(np.float32)

        return (
            final_predictions,
            selected_scores,
            np.asarray(
                v11_semantic_scores,
                dtype=np.float32
            ),
            old_release
        )

    def predict(
        self,
        frame
    ):
        (
            base_predictions,
            base_scores,
            full_semantic_scores,
            old_release
        ) = self._compute_v12_outputs(
            frame
        )

        candidate_mask = np.isin(
            base_predictions,
            V13_SEARCH_ACTIONS
        )
        if not candidate_mask.any():
            self.v12_model.v11_model.release_after_predict = (
                old_release
            )
            if old_release:
                self.v12_model.v11_model._release_runtime_classifier()
            return base_predictions

        candidate_indices = np.flatnonzero(
            candidate_mask
        )
        candidate_frame = (
            frame.iloc[
                candidate_indices
            ].copy()
        )
        view_texts = (
            _v13_build_view_texts(
                candidate_frame
            )
        )

        v11_model = (
            self.v12_model.v11_model
        )
        v11_model._build_runtime_classifier()

        view_outputs = {}
        for view_name in [
            "prompt",
            "history",
            "state",
        ]:
            (
                view_logits,
                view_embeddings
            ) = (
                v11_model
                ._predict_logits_and_embeddings_with_model(
                    model=(
                        v11_model
                        ._runtime_model
                    ),
                    tokenizer=(
                        v11_model
                        ._runtime_tokenizer
                    ),
                    device=(
                        v11_model
                        ._runtime_device
                    ),
                    texts=(
                        view_texts[
                            view_name
                        ]
                    ),
                    batch_size=(
                        v11_model
                        .inference_batch_size
                    )
                )
            )
            view_outputs[
                view_name
            ] = (
                view_logits,
                view_embeddings
            )

        features = (
            _v13_build_search_features(
                frame=candidate_frame,
                base_scores=(
                    base_scores[
                        candidate_indices
                    ]
                ),
                full_semantic_scores=(
                    full_semantic_scores[
                        candidate_indices
                    ]
                ),
                prompt_logits=(
                    view_outputs[
                        "prompt"
                    ][0]
                ),
                history_logits=(
                    view_outputs[
                        "history"
                    ][0]
                ),
                state_logits=(
                    view_outputs[
                        "state"
                    ][0]
                ),
                prompt_embeddings=(
                    view_outputs[
                        "prompt"
                    ][1]
                ),
                history_embeddings=(
                    view_outputs[
                        "history"
                    ][1]
                ),
                state_embeddings=(
                    view_outputs[
                        "state"
                    ][1]
                ),
                class_names=self.classes_
            )
        )

        probabilities = (
            self.specialist_model
            .predict_proba(
                features
            )
        )
        specialist_classes = np.asarray(
            self.specialist_model.classes_
        ).astype(str)
        specialist_order = np.argsort(
            probabilities,
            axis=1
        )
        top_indices = (
            specialist_order[
                :,
                -1
            ]
        )
        second_indices = (
            specialist_order[
                :,
                -2
            ]
        )
        specialist_predictions = (
            specialist_classes[
                top_indices
            ]
        )
        row_indices = np.arange(
            len(candidate_indices)
        )
        specialist_confidence = (
            probabilities[
                row_indices,
                top_indices
            ]
        )
        specialist_margin = (
            specialist_confidence
            - probabilities[
                row_indices,
                second_indices
            ]
        )

        search_indices = (
            _v13_search_indices(
                self.classes_
            )
        )
        base_search_scores = (
            _v13_row_normalize(
                base_scores[
                    candidate_indices
                ]
            )[
                :,
                search_indices
            ]
        )
        base_margin = (
            _v13_score_margin(
                base_search_scores
            )
        )

        override_local_mask = (
            specialist_predictions
            != base_predictions[
                candidate_indices
            ]
        )
        override_local_mask &= (
            specialist_confidence
            >= self.confidence_threshold
        )
        override_local_mask &= (
            specialist_margin
            >= self.specialist_margin_threshold
        )
        override_local_mask &= (
            base_margin
            <= self.base_margin_max
        )

        final_predictions = (
            base_predictions.copy()
        )
        override_indices = (
            candidate_indices[
                override_local_mask
            ]
        )
        final_predictions[
            override_indices
        ] = specialist_predictions[
            override_local_mask
        ]

        v11_model.release_after_predict = (
            old_release
        )
        if old_release:
            v11_model._release_runtime_classifier()

        return final_predictions

    def fit(
        self,
        frame,
        y=None
    ):
        return self

    def __getstate__(
        self
    ):
        state = self.__dict__.copy()
        v12_model = state.get(
            "v12_model"
        )
        if v12_model is not None:
            for inner_model in [
                getattr(
                    v12_model,
                    "v9_model",
                    None
                ),
                getattr(
                    v12_model,
                    "v11_model",
                    None
                ),
            ]:
                if inner_model is None:
                    continue
                if hasattr(
                    inner_model,
                    "_release_runtime_classifier"
                ):
                    inner_model._release_runtime_classifier()
        return state



def find_test_path(base_dir):
    candidates = [
        base_dir / "data" / "test.jsonl",
        base_dir / "open" / "test.jsonl",
        Path("/content/data/test.jsonl"),
        Path("/content/open/test.jsonl")
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "test.jsonl을 찾을 수 없습니다."
    )


def load_test_dataframe(test_path):
    rows = []

    with open(
        test_path,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:
            line = line.strip()

            if line == "":
                continue

            obj = json.loads(line)

            rows.append({
                "id": obj.get("id"),
                "current_prompt": obj.get(
                    "current_prompt",
                    ""
                ),
                "history": obj.get(
                    "history",
                    []
                ),
                "session_meta": obj.get(
                    "session_meta",
                    {}
                )
            })

    return pd.DataFrame(rows)


def main():
    total_start_time = time.time()

    base_dir = Path(
        __file__
    ).resolve().parent

    model_path = (
        base_dir
        / "model"
        / "final_model.joblib"
    )

    output_dir = (
        base_dir
        / "output"
    )

    output_path = (
        output_dir
        / "submission.csv"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            "model/final_model.joblib이 없습니다."
        )

    test_path = find_test_path(
        base_dir
    )

    test_df = load_test_dataframe(
        test_path
    )

    if len(test_df) == 0:
        raise ValueError(
            "테스트 데이터가 비어 있습니다."
        )

    model_input_df = prepare_model_input(
        test_df
    )

    load_start_time = time.time()

    model = joblib.load(
        model_path
    )

    load_elapsed_sec = (
        time.time()
        - load_start_time
    )

    predictions = model.predict(
        model_input_df
    )

    submission = pd.DataFrame({
        "id": test_df["id"],
        "action": predictions
    })

    if submission.columns.tolist() != [
        "id",
        "action"
    ]:
        raise ValueError(
            "submission 컬럼 오류"
        )

    if len(submission) != len(test_df):
        raise ValueError(
            "예측 행 수 오류"
        )

    if submission["id"].isna().any():
        raise ValueError(
            "id 결측치가 있습니다."
        )

    if submission["action"].isna().any():
        raise ValueError(
            "action 결측치가 있습니다."
        )

    if submission["id"].duplicated().any():
        raise ValueError(
            "id 중복이 있습니다."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    submission.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    total_elapsed_sec = (
        time.time()
        - total_start_time
    )

    print("추론 완료")
    print("입력:", test_path)
    print("출력:", output_path)
    print("행 수:", len(submission))
    print(
        "모델 로딩 시간:",
        round(
            load_elapsed_sec,
            2
        ),
        "초"
    )
    print(
        "전체 실행 시간:",
        round(
            total_elapsed_sec,
            2
        ),
        "초"
    )
    print(
        "CUDA 사용 가능:",
        torch.cuda.is_available()
    )


if __name__ == "__main__":
    main()
