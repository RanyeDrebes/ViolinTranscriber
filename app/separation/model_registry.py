"""Explicit, auditable model entries. Model-weight rights are tracked per file."""

from __future__ import annotations

from app.separation.base_separator import ModelInfo


VOC_FT_MODEL = ModelInfo(
    model_id="uvr-mdx-voc-ft",
    name="UVR MDX-Net Voc_FT (Vocal / Instrumental)",
    filename="UVR-MDX-NET-Voc_FT.onnx",
    family="MDX-Net / ONNX",
    source_url=(
        "https://github.com/TRvlvr/model_repo/releases/download/"
        "all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx"
    ),
    sha256="534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111",
    size_bytes=66_762_490,
    license_status="Ungeklärt",
    license_note=(
        "Für diese konkrete Gewichtsdatei ist keine eindeutige Lizenz hinterlegt. "
        "Die UVR-Code-Lizenz allein belegt keine Modelllizenz. Nur laden und nutzen, "
        "wenn du die nötigen Rechte dafür hast."
    ),
    attribution="Ultimate Vocal Remover (UVR), Anjok07, aufr33 und MDX-Net-Autoren",
    downloadable=True,
    primary_stem="Vocals",
)

INST_HQ_4_MODEL = ModelInfo(
    model_id="uvr-mdx-inst-hq-4",
    name="UVR MDX-Net Inst_HQ_4 (Instrumental)",
    filename="UVR-MDX-NET-Inst_HQ_4.onnx",
    family="MDX-Net / ONNX",
    source_url=(
        "https://github.com/TRvlvr/model_repo/releases/download/"
        "all_public_uvr_models/UVR-MDX-NET-Inst_HQ_4.onnx"
    ),
    sha256="3c4b5b9b05090fdf238f38ba5046813982d50e2a652e9cb3324ea79720c3c9c8",
    size_bytes=59_074_342,
    license_status="Ungeklärt",
    license_note=(
        "Die Gewichtsdatei ist separat von der UVR-Software zu lizenzieren. Für genau diese Datei ist "
        "keine eindeutige Lizenzbestätigung dokumentiert. Nur herunterladen und nutzen, wenn du die nötigen Rechte hast."
    ),
    attribution="Ultimate Vocal Remover (UVR), Anjok07, aufr33 und MDX-Net-Autoren",
    downloadable=True,
    primary_stem="Instrumental",
)


BUILTIN_MODELS: tuple[ModelInfo, ...] = (VOC_FT_MODEL, INST_HQ_4_MODEL)
