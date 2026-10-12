# Prompt: build the Sprint 2 documents in the Group 3 house style

You are formatting the Sprint 2 documents for **REI504M Cloud Computing and Big Data, Group 3**
(project "Virtual Forest: Tree Parameter Prediction", client Orb ehf). Start from the course
templates for the section structure and content, and apply the exact look of our Sprint 1
documents described below, so all sprints look like one consistent set.

Every value below was read from the Sprint 1 files we submitted on 24 September 2026
(Project plan v3.0, Status report 1, Risk assessment v3.0). Use them exactly.


## 1. Inputs and outputs

Course templates for Sprint 2 (folder `Project Management & Templates`):
- `Project plan_template_2.docx`: section structure for the project plan
- `Status_Report_2_Translated.docx`: section structure for the status report
- `Risk Assessment_template.docx`: section structure for the risk assessment

Keep every section the template asks for, in the template's order. Replace the template's look
with the style in this file.

Output file names:
- `REI504M_Group3_Sprint2_Project-Plan_v1.0.docx`
- `REI504M_Group3_Sprint2_Status-Report_v1.0.docx`
- `REI504M_Group3_Sprint2_Risk-Assessment_v1.0.docx`

Raise the version number (v1.1, v2.0 ...) on every revision, and update it everywhere at the
same time: the file name, the cover page, the running header and the version history table.

Canvas only accepts **zip, pdf and xls** for these assignments, not .docx. Hand in PDFs
exported from Word, or the .docx files inside a zip.


## 2. Tools we used

- **python-docx** builds the .docx files with the styles below.
- **Microsoft Word** is used at the end: open each file, right-click the table of contents and
  choose Update Field, save, then File > Save As > PDF. Do this last, because rebuilding a
  document from a script resets the contents page.
- **Mermaid CLI (`mmdc`)** draws the diagrams (system design, Gantt chart).
- **matplotlib** draws the charts (burndown, organisation chart), saved as PNG at 300 dpi.
- **Document properties:** set Title (for example "Virtual Forest: Tree Parameter
  Prediction. Project plan for Sprint 2, version 1.0") and Author (the project manager,
  Soukaïna Mahboub Mehboub, as in Sprint 1). Export the PDF from Word, not from a browser or
  a converter, so the PDF looks like a normal Word export.


## 3. Page setup

| Setting | Value |
|---|---|
| Paper | A4 (21.0 x 29.7 cm), portrait |
| Margins | 2.54 cm on all four sides |
| Header / footer distance | 1.27 cm |
| Different first page | Yes. The cover page has no header and no footer |
| Text width | 15.9 cm (used for full-width images and the header tab stop) |


## 4. Colours

| Name | Hex | Used for |
|---|---|---|
| Navy | `#1F4E79` | Title, Heading 1, Heading 3, table header rows, left part of the running header |
| Blue | `#2E75B6` | Heading 2, cover subtitle |
| Body text | `#202020` | All normal text |
| Grey | `#595959` | Captions, the cover date, the right part of the header, the footer |
| Light blue line | `#BFD3E6` | Table borders, the line under the running header |
| Row band | `#F4F8FC` | Every second body row in tables |
| White | `#FFFFFF` | Text in table header rows |

Figure colours (keep the same meaning in every sprint):

| Meaning | Fill | Border |
|---|---|---|
| Provided by Orb | `#d6efd6` (box) / `#eaf6ea` (group) | `#3c763d` |
| Built by Group 3 | `#d9e8f7` (box) / `#eaf2fb` (group) | `#31708f` |
| Later or stretch goals | `#e4e4e4` (box) / `#f5f5f5` (group) | `#888888` |
| Behind plan (charts) | `#d9534f` at 13 % opacity | none |
| Ideal line (charts) | `#888888` dashed | none |
| Actual line (charts) | `#31708f`, 2.4 pt, round markers | none |


## 5. Fonts and paragraph styles

Font everywhere: **Segoe UI** (also set as the theme font, so Word does not fall back to
Calibri).

| Style | Size | Weight | Colour | Spacing |
|---|---|---|---|---|
| Normal | 10.5 pt | regular | `#202020` | 0 before, 7 pt after, line spacing 1.18 (Word "multiple" 283/240). Body paragraphs are **justified** |
| Heading 1 | 15 pt | bold | `#1F4E79` | 6 pt before, 3 pt after, keep with next |
| Heading 2 | 12 pt | bold | `#2E75B6` | Word default |
| Heading 3 | 10.5 pt | bold | `#1F4E79` | Word default |
| List Bullet | 10.5 pt | regular | `#202020` | 10 pt after, line spacing 1.15 |
| Caption (direct formatting) | 8.5 pt | italic | `#595959` | 4 pt before, 14 pt after, left aligned |
| Table text | 9 pt | regular | `#202020` | notes inside tables 8.5 pt |

Use the real Heading 1/2/3 styles (not bold Normal text), so the table of contents picks them up.


## 6. Cover page (page 1)

All lines centred, in this order:

| Line | Example (Project plan) | Format |
|---|---|---|
| Title | Virtual Forest: Tree Parameter Prediction | 28 pt bold navy, 160 pt space before, 6 pt after |
| Subtitle | Deep learning on HPC for forest inventory parameters | 13 pt blue `#2E75B6`, 0 after |
| Empty line | | 10 pt before and after |
| Document | Project plan for Sprint 2 | 11.5 pt, 5 pt after |
| Version | Version 1.0 | 11.5 pt, 5 pt after |
| Course | REI504M Cloud Computing and Big Data | 11.5 pt, 5 pt after |
| University | University of Iceland | 11.5 pt, 5 pt after |
| Group | Group 3 | 11.5 pt, 5 pt after |
| Client | Client: Orb ehf | 11.5 pt, 5 pt after |
| Date | 15 October 2026 | 10.5 pt grey `#595959`, 80 pt space before |

Variations used in Sprint 1:
- **Status report:** the title is "Status Report 2" and the subtitle is the project name.
  After "Client: Orb ehf" add "Project manager: Soukaïna Mahboub Mehboub" and the period it
  covers, for example "Period: 25 September to 15 October 2026".
- **Risk assessment:** the title is "Risk Assessment", the subtitle is the project name, and
  the document line reads "Sprint 2, Gate 2".

Page 2 starts with **Table of contents**: 15 pt bold navy, 20 pt before, 6 pt after, followed
by a Word TOC field (headings 1 to 3). Then come the "Group members" table and the "Version
history" table (Name, Date, Reason for change, Version), then the body.


## 7. Running header and footer (every page except the cover)

Header, one line:
- **Left:** `Virtual Forest: Tree Parameter Prediction`, 8 pt, navy `#1F4E79`
- **Right** (right tab stop at 15.9 cm): `Project plan, Sprint 2  |  Version 1.0  |  15 October 2026`,
  8 pt, grey `#595959`. Use two spaces on each side of the `|`.
  - Status report: `Status report 2, Sprint 2  |  15 October 2026`
  - Risk assessment: `Risk assessment, Sprint 2  |  Version 1.0  |  15 October 2026`
- A thin line under the header: bottom paragraph border, single, 0.75 pt, colour `#BFD3E6`,
  6 pt from the text.

Footer: `Page X of Y`, centred, 8.5 pt grey, with Word PAGE and NUMPAGES fields so the numbers
are real.

Check after every revision that the header shows the **current** version and date. In Sprint 1
an old header that still said "Version 1.0" was a real mistake we had to fix.


## 8. Tables

| Setting | Value |
|---|---|
| Base style | Table Grid |
| Width | Full text width |
| Borders | All borders single, 0.5 pt, colour `#BFD3E6` |
| Cell padding | 3 pt top and bottom, 5.5 pt left and right |
| Header row | Fill `#1F4E79`, text white, bold, 9 pt. Marked "Repeat as header row" so it repeats on every page |
| Body rows | 9 pt. Alternate rows filled `#F4F8FC`, the others white (start with white on the first body row) |
| Caption | **Below** the table: `Table N. One sentence ending with a full stop.` (8.5 pt italic grey) |

Number tables 1, 2, 3 ... through the whole document. Every table except the group members
and version history tables has a caption, and the text refers to it ("Table 4 shows ...").


## 9. Figures

- PNG at **300 dpi**, inserted at the **full text width (15.75 cm)**, centred on its own line.
- Caption **below** the figure: `Figure N. One sentence that also says what the colours mean.`
  For example: "Figure 1. How the system solution is put together. Green is provided by Orb,
  blue is built by Group 3, grey is for later."
- **Mermaid diagrams:** flowcharts use the Orb green / Group 3 blue / grey colours from
  section 4 with `classDef`, and subgraphs for "Provided by Orb", "Built by Group 3" and
  "Stretch goals". Use `<br/>` for line breaks inside boxes and short phrases, not sentences.
- **Gantt chart:** Mermaid gantt with `dateFormat YYYY-MM-DD`, `axisFormat %d %b`, one
  section per sprint, `:done` for finished tasks, `:active` for the current one, `:crit` for
  risky ones, and `:milestone` with 0d for the gates. Render with this config file
  (`mmd-config.json`) so the text stays readable when the image is shrunk to the page:

```json
{
  "gantt": {
    "fontSize": 26,
    "sectionFontSize": 26,
    "barHeight": 34,
    "barGap": 8,
    "topPadding": 60,
    "leftPadding": 200,
    "gridLineStartPadding": 40,
    "numberSectionStyles": 4
  }
}
```

  Example command: `mmdc -i fig3.mmd -o Figure3_Gantt.png -c mmd-config.json -b white -w 2400`

- **matplotlib charts:** figure size 6.2 x 3.2 inches, title 10 pt, legend 7.5 pt without a
  frame, light grid (alpha 0.25), top and right spines hidden, dates formatted `%d %b`,
  `fig.tight_layout()`, saved with `dpi=300`. Short notes on the chart are 7.5 pt in
  `#333333` with thin grey arrows.

Figures used in Sprint 1, to update for Sprint 2: Figure 1 system design (Mermaid),
Figure 2 organisation chart (matplotlib), Figure 3 Gantt (Mermaid), Figure 4 burndown
(matplotlib). For Sprint 2, the burndown becomes the Sprint 2 burndown.


## 10. Writing style

- Plain, clear English. Short sentences. British spelling (organisation, metres, analyse).
- **Never use em dashes (—).** Use commas, full stops or colons instead.
- Dates: "15 October 2026" in text, "15 Oct 2026" inside tables.
- Units: metres, with the number first ("1.3 m", "within 1 mm").
- Lists use the List Bullet style; do not type "-" or "•" by hand.
- Be honest about status. Anything not finished is "Planned" or "In progress", never written
  as done. Milestones are marked **Met**, **Partly met** or **Not met**, with a reason for
  anything not met. Numbers must be recomputed from the data, not copied from memory.
- Every number, name and date must agree across the three documents (plan, status report,
  risk assessment).
- Do not mention other student groups anywhere in our documents.


## 11. Final checklist before handing in

- [ ] Every section of the course template is there, in its order
- [ ] Cover, running header, version history and file name all show the same version and date
- [ ] No header or footer on the cover page; "Page X of Y" works on the other pages
- [ ] Table of contents updated in Word (no "Update Field" placeholder left)
- [ ] All tables: navy header row, banded rows, caption below, numbered in order
- [ ] All figures: 300 dpi, full width, caption below, colours explained
- [ ] No em dashes anywhere (search the text for "—")
- [ ] Status words honest (Planned / In progress / Done, Met / Partly met / Not met)
- [ ] Title and Author set in File > Info > Properties
- [ ] Exported to PDF from Word (or zipped), since Canvas does not accept .docx
