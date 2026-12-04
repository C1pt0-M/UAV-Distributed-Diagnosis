"""
One-Click Overleaf Bundle Builder (Plan A)
==========================================
Packs `paper/draft_cep/main.tex`, `references.bib`, official `elsarticle-num.bst`,
and all publication vector figures (`figures/fig1..fig5.pdf`) into a single
self-contained `paper/overleaf_cep.zip` ready for:
  Overleaf -> New Project -> Upload Project
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DRAFT_DIR = ROOT / "paper" / "draft_cep"
TMPL_DIR = ROOT / "paper" / "templates" / "elsevier_elsarticle"
FIG_SRC = ROOT / "anisotropic_fedsysid_pilot_v1" / "figures"
OUT_ZIP = ROOT / "paper" / "overleaf_cep.zip"

FIG_NAMES = [
    "fig1_architecture.pdf",
    "fig2_geometry_mechanism.pdf",
    "fig3_pathA_verification.pdf",
    "fig4_simulation_and_ablation.pdf",
    "fig5_real_flights.pdf",
]


def main():
    added = []
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in ["main.tex", "references.bib"]:
            src = DRAFT_DIR / fname
            if not src.exists():
                raise FileNotFoundError(f"Missing draft file: {src}")
            zf.write(src, arcname=fname)
            added.append(fname)

        bst = TMPL_DIR / "elsarticle-num.bst"
        if bst.exists():
            zf.write(bst, arcname="elsarticle-num.bst")
            added.append("elsarticle-num.bst")

        for fig_name in FIG_NAMES:
            src = FIG_SRC / fig_name
            if not src.exists():
                raise FileNotFoundError(f"Missing figure PDF: {src}")
            arc = f"figures/{fig_name}"
            zf.write(src, arcname=arc)
            added.append(arc)

    size_kb = OUT_ZIP.stat().st_size / 1024.0
    print(f"[OK] Built Overleaf bundle: {OUT_ZIP} ({size_kb:.1f} KB, {len(added)} files)")
    for item in added:
        print(f"  - {item}")


if __name__ == "__main__":
    main()
