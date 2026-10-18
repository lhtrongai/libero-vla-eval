"""Split a LIBERO-Plus task name into its LIBERO base task and its perturbation suffix.

A LIBERO-Plus task name is the name of one of the original LIBERO tasks followed by one perturbation suffix:
  camera viewpoints      _view_<5 numbers>_initstate_<k>
  robot initial states   _view_0_0_100_0_0_initstate_<k>
  language instructions  _language_<k>_view_0_0_100_0_0_initstate_0
  sensor noise           _view_0_0_100_0_0_initstate_0_noise_<k>
  light conditions       _light_<k>
  background textures    _table_<k> or _tb_<k>
  objects layout         _add_<k> or _level<k>_sample<m>, with _moved in front on some LIBERO-Goal tasks
The pattern below covers every name in LIBERO-Plus task_classification.json at commit 4976dc3
(4 suites, 7 categories, 10,030 names); each name maps to one of the 10 original task names of its suite.
A name it does not cover raises ValueError instead of passing through unchanged.
"""
import re

SUFFIX = re.compile(
    r"^(?P<base>.+?)"
    r"(?P<suffix>(?:_moved)?(?:_add_\d+|_level\d+_sample\d+)"
    r"|_(?:table|tb|light)_\d+"
    r"|(?:_language_\d+)?_view(?:_-?\d+){5}_initstate_\d+(?:_noise_\d+)?)$")


def split_name(name):
    """(base task name, suffix) of a LIBERO-Plus task name; a trailing .bddl is ignored."""
    stem = name[:-len(".bddl")] if name.endswith(".bddl") else name
    m = SUFFIX.match(stem)
    if not m:
        raise ValueError(f"not a LIBERO-Plus task name: {name!r}")
    return m["base"], m["suffix"]


def base_language(name):
    """Instruction of the original LIBERO task behind a LIBERO-Plus task name, built with LIBERO's own rule
    (file name with underscores as spaces; LIBERO-10 names drop their SCENE prefix)."""
    base, _ = split_name(name)
    if base[0].isupper():
        start = base.find("SCENE") + (8 if "SCENE10" in base else 7)
        base = base[start:]
    return " ".join(base.split("_"))


def view_params(name):
    """The numbers after _view_ (camera pose and initial-state code) with spaces, or '' if the name has none."""
    _, suffix = split_name(name)
    if "_view_" not in suffix:
        return ""
    return " ".join(suffix.split("_view_", 1)[1].split("_"))
