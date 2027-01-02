# EndNote library: set-up guide

Saved 1 January 2027. One library serves the whole PhD; it starts with Paper 3 and the thesis. The
journal and the citation style are not settled, and EndNote can change the style at any time. The
steps follow the EndNote 2025 manual and have not been run yet.

Files, in `C:\Users\hntran\EndNote` (outside OneDrive):

- `PhD_references_with_PDFs.ris`: 128 references, 88 of them with a PDF. This is the file to import.
- `Journal_abbreviations.txt`: full and abbreviated names of 49 journals.

Copies for the repository are in `static_dynamic_obstacles/planning/ENDNOTE`. There,
`PhD_references.ris` has no PDF links. Importing it as well, or `He_2025_endnote.ris`, would create
duplicates.

## 1. Create the library

1. File > New.
2. Save as `PhD_References` in `C:\Users\hntran\EndNote`, not in Documents, which syncs with OneDrive
   and can damage an open library.

## 2. Import the references

1. File > Import > File, and choose `PhD_references_with_PDFs.ris`.
2. Import Option: Reference Manager (RIS). If it is not listed, choose Other Filters and find it there.
3. Duplicates: Import All. Text Translation: Unicode (UTF-8).
4. Import, then check that All References shows 128.
5. Open He 2025 and check the accent in "Villagómez Rosales". If it is garbled, delete all the
   references and import again with Unicode (UTF-8).

## 3. Copy the PDFs into the library

1. Edit > Preferences > PDF Handling: choose Author + Year + Title for the file names.
2. Open All References and press Ctrl+A.
3. References > File Attachments > Convert to Relative Links. This copies the PDFs into the library;
   the originals stay in place. It cannot be reversed.
4. Open a few PDFs from the library to check. If none is attached, stop here and report it.

## 4. Load the journal abbreviations

1. Library > Open Term Lists > Journals Term List.
2. Press Ctrl+A, then Delete Term.
3. Lists tab > Journals > Import List, and choose `Journal_abbreviations.txt`.

## 5. Make the Paper 3 group

1. Groups > Create Smart Group, named `Paper 3`.
2. Condition: Keywords, Contains, `Paper 3`. Create.
3. The group should show 82 references.

## 6. Try the styles and make a back-up

1. Switch the style in the preview between Vancouver, IEEE and APA 7th.
2. File > Compress Library (.enlx), with attachments. Save this file to OneDrive as the back-up.

## Adding a paper later

Edit > Preferences > PDF Handling can watch an import folder: a PDF saved there is added, and EndNote
looks up its details from the DOI. Check the record against the first page of the PDF, and add the
keyword `Paper 3` where it applies.

## Not yet

The Paper 3 Word file is not connected to the library: its citations are typed numbers. Once the
library shows 128 and 82 references and the PDFs open, the citations are converted in a copy of the
draft, and the style is then chosen in Word.
