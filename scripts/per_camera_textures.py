"""Render each camera with its own texture look, in the same episode and with the same physics.

Background: MuJoCo 3.3.3 and later read the sRGB tag of PNG textures. Four LIBERO PNGs carry it (the floor
tile of every scene and the salad dressing label), so with the shipped assets LIBERO-Object renders darker
than the images LIBERO's training data was rendered with ("dark"). env/make_linear_texture_assets.py removes
the tag and restores the old rendering ("training" look). Both looks decode to the same texture bytes; they
differ only in how MuJoCo uploads the texture (mjModel.tex_colorspace: sRGB gives GL_SRGB8, which the GPU
linearizes when sampling, linear gives GL_RGB8).

How it works:
1. When robosuite compiles a scene (MjSim.from_xml_string), every texture loaded from one of the tagged PNGs
   gets a twin texture with the other colorspace, and every material that uses such a texture gets a twin
   material identical in every attribute except the texture. The twins are appended at the end of the asset
   section, so every original texture and material keeps its index. Textures and materials do not enter the
   physics.
2. Right before a camera listed in the configuration is rendered (MjSim.render), the geoms that use those
   materials are pointed at the material of that camera's look (mjModel.geom_matid, which mjv_updateScene
   reads on every render), and they are restored right after. Changing the texture of a material at run time
   (mjModel.mat_texid) would have no effect: the renderer reads material textures from the copy the render
   context made when it was created. Switching a geom between two complete materials does take effect.
3. Cameras not listed render exactly as without this module.

The plan of each simulation (which geoms switch, to which material, for which look) is checked when it is
built: each twin pair must decode to identical bytes with opposite colorspaces and identical material
attributes, and no site, skin, tendon or flex may use a switched material.

camera_texture_identity() gives, for any run (with or without per-camera looks), each camera's look and a
hash of the texture content it renders, so that two cells can be checked to show each camera the same look.

Usage: set CAMERA_TEXTURE_LOOKS before the run, e.g.
    CAMERA_TEXTURE_LOOKS="agentview=dark,robot0_eye_in_hand=training"
with MuJoCo camera names and the looks "training" or "dark", and call install_from_env() before the first env
is built (run_oft_libero_logged.py and run_lerobot_libero_logged.py do this). Without the variable nothing is
patched. The asset folder in use still decides the look of cameras that are not listed. Requires MuJoCo 3.3.3
or later and the synchronous (in-process) envs the logging wrappers already require.
"""
import copy
import hashlib
import json
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from episode_logging import SRGB_TAGGED_TEXTURES, png_has_srgb_chunk

ENV_VAR = "CAMERA_TEXTURE_LOOKS"
LOOKS = ("training", "dark")
CAMERAS = ("agentview", "robot0_eye_in_hand")  # the two LIBERO cameras the policies see
TWIN_SUFFIX = "__other_texture_look"
_PLAN_ATTR = "_per_camera_texture_plan"
_OTHER_COLORSPACE = {"sRGB": "linear", "linear": "sRGB"}
# MuJoCo before 3.3.3 has no colorspace and ignores the tag: importing this module must still work there,
# because the runners import it in every run; only install() needs the newer MuJoCo.
_HAS_COLORSPACE = hasattr(mujoco, "mjtColorSpace")
_RGB = int(mujoco.mjtTextureRole.mjTEXROLE_RGB) if hasattr(mujoco, "mjtTextureRole") else 0
_SRGB = int(mujoco.mjtColorSpace.mjCOLORSPACE_SRGB) if _HAS_COLORSPACE else None
_LINEAR = int(mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR) if _HAS_COLORSPACE else None
_MATERIAL_FIELDS = ("mat_rgba", "mat_emission", "mat_specular", "mat_shininess", "mat_reflectance",
                    "mat_metallic", "mat_roughness", "mat_texrepeat", "mat_texuniform")

_camera_looks = {}
_originals = {}
_last_plan = {}


def parse_looks(spec):
    """'agentview=dark,robot0_eye_in_hand=training' -> {'agentview': 'dark', 'robot0_eye_in_hand': 'training'}."""
    looks = {}
    for item in filter(None, (part.strip() for part in spec.split(","))):
        camera, sep, look = (s.strip() for s in item.partition("="))
        if not sep or not camera or look not in LOOKS:
            raise ValueError(f"{ENV_VAR}: '{item}' is not camera=look with look in {LOOKS}")
        if camera in looks:
            raise ValueError(f"{ENV_VAR}: camera '{camera}' is listed twice")
        looks[camera] = look
    return looks


def set_camera_looks(looks):
    """Change the look of each camera from the next render on (the checks render several conditions per state)."""
    for camera, look in looks.items():
        if look not in LOOKS:
            raise ValueError(f"look of '{camera}' must be one of {LOOKS}, got '{look}'")
    _camera_looks.clear()
    _camera_looks.update(looks)


def _is_tagged_file(path):
    path = path.replace("\\", "/")
    return any(path.endswith("/" + rel) for rel in SRGB_TAGGED_TEXTURES)


def _colorspace_of(texture):
    """Colorspace MuJoCo gives the texture: the explicit attribute, else the PNG's sRGB tag ('auto')."""
    explicit = texture.get("colorspace", "auto")
    if explicit != "auto":
        return explicit
    path = texture.get("file")
    if not os.path.isabs(path):
        raise ValueError(f"texture '{texture.get('name')}' has a relative file path ({path}); expected absolute")
    return "sRGB" if png_has_srgb_chunk(path) else "linear"


def add_twins(xml):
    """Return the MJCF string with a twin of every tagged texture (other colorspace) and of every material using one.

    The original text is not touched: the twins are inserted just before the last </asset>.
    """
    if TWIN_SUFFIX in xml:
        return xml
    root = ET.fromstring(xml)
    assets = root.findall("asset")
    tagged = {}
    for asset in assets:
        for texture in asset.findall("texture"):
            if texture.get("name") and texture.get("file") and _is_tagged_file(texture.get("file")):
                tagged[texture.get("name")] = texture
    if not tagged:
        return xml
    twins = []
    for name, texture in tagged.items():
        twin = ET.Element("texture", dict(texture.attrib))
        twin.set("name", name + TWIN_SUFFIX)
        twin.set("colorspace", _OTHER_COLORSPACE[_colorspace_of(texture)])
        twins.append(twin)
    for asset in assets:
        for material in asset.findall("material"):
            refs = [material.get("texture")] + [layer.get("texture") for layer in material.findall("layer")]
            if not material.get("name") or not any(ref in tagged for ref in refs):
                continue
            twin = copy.deepcopy(material)
            twin.tail = None
            twin.set("name", material.get("name") + TWIN_SUFFIX)
            for element in [twin] + twin.findall("layer"):
                if element.get("texture") in tagged:
                    element.set("texture", element.get("texture") + TWIN_SUFFIX)
            twins.append(twin)
    end = xml.rfind("</asset>")
    if end < 0:
        raise ValueError("no </asset> in the scene XML")
    return xml[:end] + "".join(ET.tostring(t, encoding="unicode") for t in twins) + xml[end:]


def _texture_bytes(m, tex):
    size = int(m.tex_width[tex]) * int(m.tex_height[tex]) * int(m.tex_nchannel[tex])
    return m.tex_data[m.tex_adr[tex]:m.tex_adr[tex] + size]


def _build_plan(sim):
    m = sim.model._model
    twin_of = {}
    for i in range(m.nmat):
        name = m.mat(i).name
        if name.endswith(TWIN_SUFFIX):
            twin_of[m.mat(name[: -len(TWIN_SUFFIX)]).id] = i
    if not twin_of:
        raise RuntimeError("camera texture looks requested, but the scene has no texture loaded from an sRGB-tagged "
                           "LIBERO PNG, so there is nothing to switch")
    look_of = {}
    for orig, twin in twin_of.items():
        t_orig, t_twin = int(m.mat_texid[orig, _RGB]), int(m.mat_texid[twin, _RGB])
        names = f"materials '{m.mat(orig).name}' / '{m.mat(twin).name}'"
        if {int(m.tex_colorspace[t_orig]), int(m.tex_colorspace[t_twin])} != {_SRGB, _LINEAR}:
            raise RuntimeError(f"{names}: textures do not have opposite colorspaces")
        for field in ("tex_type", "tex_width", "tex_height", "tex_nchannel"):
            if getattr(m, field)[t_orig] != getattr(m, field)[t_twin]:
                raise RuntimeError(f"{names}: textures differ in {field}")
        if not np.array_equal(_texture_bytes(m, t_orig), _texture_bytes(m, t_twin)):
            raise RuntimeError(f"{names}: textures decode to different bytes")
        for field in _MATERIAL_FIELDS:
            if not np.array_equal(getattr(m, field)[orig], getattr(m, field)[twin]):
                raise RuntimeError(f"{names}: materials differ in {field}")
        other_roles = [r for r in range(m.mat_texid.shape[1]) if r != _RGB]
        if not np.array_equal(m.mat_texid[orig, other_roles], m.mat_texid[twin, other_roles]):
            raise RuntimeError(f"{names}: materials differ in a non-color texture role")
        look_of[orig] = "dark" if int(m.tex_colorspace[t_orig]) == _SRGB else "training"
    switched = list(twin_of)
    for field in ("site_matid", "skin_matid", "tendon_matid", "flex_matid"):
        if np.isin(getattr(m, field), switched + list(twin_of.values())).any():
            raise RuntimeError(f"a switched material is used through {field}; only geoms are supported")
    if np.isin(m.geom_matid, list(twin_of.values())).any():
        raise RuntimeError("a geom already uses a twin material")
    geoms = np.flatnonzero(np.isin(m.geom_matid, switched))
    base = m.geom_matid[geoms].copy()
    materials = {look: np.array([g if look_of[g] == look else twin_of[g] for g in base], dtype=m.geom_matid.dtype)
                 for look in LOOKS}
    cameras = {name: m.camera(name).id for name in _camera_looks}  # raises if a camera does not exist
    plan = {"geoms": geoms, "materials": materials, "cameras": cameras,
            "summary": {"geoms": [m.geom(int(g)).name or f"geom {int(g)}" for g in geoms],
                        "materials": {m.mat(o).name: look_of[o] for o in switched}}}
    _last_plan.clear()
    _last_plan.update(plan["summary"])
    return plan


def plan_for(sim):
    """The switching plan of this simulation (built and checked on first use; a hard reset builds a new sim)."""
    plan = sim.__dict__.get(_PLAN_ATTR)
    if plan is None:
        plan = _build_plan(sim)
        sim.__dict__[_PLAN_ATTR] = plan
    return plan


def _from_xml_string(cls, xml):
    return _originals["from_xml_string"].__func__(cls, add_twins(xml))


def _render(self, width=None, height=None, *, camera_name=None, **kwargs):
    look = _camera_looks.get(camera_name) if camera_name is not None else None
    if look is None:
        return _originals["render"](self, width, height, camera_name=camera_name, **kwargs)
    plan = plan_for(self)
    matid = self.model._model.geom_matid
    saved = matid[plan["geoms"]].copy()
    matid[plan["geoms"]] = plan["materials"][look]
    try:
        return _originals["render"](self, width, height, camera_name=camera_name, **kwargs)
    finally:
        matid[plan["geoms"]] = saved


def install(looks):
    """Patch robosuite's MjSim once and set the look of each listed camera. Call before any env is built."""
    if not _HAS_COLORSPACE:
        raise RuntimeError(f"MuJoCo {mujoco.__version__} ignores the sRGB tag; both looks would be identical")
    from robosuite.utils.binding_utils import MjSim

    set_camera_looks(looks)
    if not _originals:
        _originals["from_xml_string"] = MjSim.__dict__["from_xml_string"]
        _originals["render"] = MjSim.render
        MjSim.from_xml_string = classmethod(_from_xml_string)
        MjSim.render = _render
    return dict(_camera_looks)


def install_from_env():
    """Install from CAMERA_TEXTURE_LOOKS; returns the looks, or None (nothing patched) when the variable is unset."""
    spec = os.environ.get(ENV_VAR, "").strip()
    return install(parse_looks(spec)) if spec else None


def describe():
    """Run metadata: requested looks and method; None when the module is not active."""
    if not _originals:
        return None
    return {"looks": dict(_camera_looks), "variable": os.environ.get(ENV_VAR),
            "method": "per-camera switch of geom_matid between twin materials whose textures differ only in "
                      "colorspace", "last_plan": dict(_last_plan) or None}


def episode_record(sim):
    """Per-episode record: the looks and the geoms switched in this episode's simulation; None when inactive."""
    if not _originals or not _camera_looks:
        return None
    plan = plan_for(sim)
    return {"looks": dict(_camera_looks), "switched_geoms": len(plan["geoms"])}


def camera_texture_identity(assets_dir, cameras=CAMERAS):
    """Per camera: its look and a hash of the texture content it renders, for the sRGB-tagged LIBERO textures.

    Works with or without install(). The tagged PNGs of the asset folder are compiled by MuJoCo with the
    colorspace each camera renders them with (its configured look, else what the file's tag gives), and the
    hash covers the decoded bytes, size and colorspace, not the file bytes: a file with and one without the tag
    decode to the same bytes, so two runs whose camera renders the same look get the same hash for that camera
    whatever asset folder they use. For a run without per-camera looks every camera gets the same hash.
    Metadata must not stop a run: on any error the result holds the error instead.
    """
    try:
        files = [rel for rel in SRGB_TAGGED_TEXTURES if os.path.exists(os.path.join(assets_dir, rel))]
        if not files:
            return {"error": f"no sRGB-tagged LIBERO texture found under {assets_dir}"}
        identity = {}
        for camera in cameras:
            look = _camera_looks.get(camera) if _originals else None
            colorspace = {None: "auto", "dark": "sRGB", "training": "linear"}[look]
            attribute = f' colorspace="{colorspace}"' if _HAS_COLORSPACE else ""
            xml = "<mujoco><asset>" + "".join(
                f'<texture name="t{i}" type="2d"{attribute} file="{os.path.join(assets_dir, rel)}"/>'
                for i, rel in enumerate(files)) + "</asset></mujoco>"
            m = mujoco.MjModel.from_xml_string(xml)
            textures = {}
            for i, rel in enumerate(files):
                textures[rel] = {
                    "colorspace": "sRGB" if _HAS_COLORSPACE and int(m.tex_colorspace[i]) == _SRGB else "linear",
                    "size": [int(m.tex_width[i]), int(m.tex_height[i]), int(m.tex_nchannel[i])],
                    "data_sha1": hashlib.sha1(np.ascontiguousarray(_texture_bytes(m, i)).tobytes()).hexdigest(),
                }
            spaces = {t["colorspace"] for t in textures.values()}
            identity[camera] = {
                "look": look or ("dark" if spaces == {"sRGB"} else "training" if spaces == {"linear"} else "mixed"),
                "sha1": hashlib.sha1(json.dumps(textures, sort_keys=True).encode()).hexdigest(),
                "textures": textures,
            }
        return identity
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
