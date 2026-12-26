
import re
import streamlit as st
import pymupdf


def show_highlighted_pdf(pdf_bytes, page_number, passage):
    if not pdf_bytes:
        st.error("PDF data is missing.")
        return

    try:
        page_number = int(page_number)
    except (TypeError, ValueError):
        st.error("The citation has no valid page number.")
        return

    if page_number < 1:
        st.error("Invalid PDF page number.")
        return

    if not passage or not passage.strip():
        st.warning("No supporting passage is available.")
        return

    try:
        with pymupdf.open(
            stream=pdf_bytes,
            filetype="pdf"
        ) as document:

            if page_number > len(document):
                st.error("The cited page does not exist in this PDF.")
                return

            page = document[page_number - 1]
            matches = page.search_for(passage)

            # If the full passage does not match, try shorter phrases.
            if not matches:
                words = passage.split()

                for size in (12, 8, 5, 3):
                    if len(words) < size:
                        continue

                    found = False

                    for start in range(len(words) - size + 1):
                        phrase = " ".join(words[start:start + size])
                        matches = page.search_for(phrase)

                        if matches:
                            found = True
                            break

                    if found:
                        break

            if matches:
                for rect in matches:
                    annotation = page.add_highlight_annot(rect)
                    annotation.update()

                st.success("Supporting passage highlighted.")
            else:
                st.warning(
                    "The page was found, but the passage could not "
                    "be highlighted automatically."
                )

            image = page.get_pixmap(
                matrix=pymupdf.Matrix(1.5, 1.5),
                alpha=False,
                annots=True
            )

            st.image(
                image.tobytes("png"),
                caption=f"Source PDF — page {page_number}",
                use_container_width=True
            )

    except Exception as error:
        st.error(f"Unable to display this PDF: {error}")
