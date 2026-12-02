"""Export the vector overview with its original schematic insets."""
import argparse
from io import BytesIO
from pathlib import Path

from cairocffi import PDF_METADATA_CREATE_DATE
from cairosvg.surface import PDFSurface
from pikepdf import Name, Pdf, PdfImage


class ReleasePDF(PDFSurface):
    def finish(self):
        self.cairo.set_metadata(PDF_METADATA_CREATE_DATE, "2026-11-22T00:00:00Z")
        super().finish()


def export(svg, pdf):
    vector_pdf = ReleasePDF.convert(url=str(svg))
    with Pdf.open(BytesIO(vector_pdf)) as artwork:
        for inset in artwork.pages[0].images.values():
            with BytesIO() as compressed:
                picture = PdfImage(inset).as_pil_image()
                picture.save(compressed, "JPEG", quality=98, subsampling=0, optimize=True)
                inset.write(compressed.getvalue(), filter=Name.DCTDecode)
        artwork.save(pdf, deterministic_id=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("svg", type=Path)
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()
    export(args.svg, args.pdf)
