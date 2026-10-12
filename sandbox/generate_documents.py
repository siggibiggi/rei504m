import os
from datetime import datetime
import docx
from docx.shared import Pt, Cm, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

# Input files
TEMPLATE_DIR = "."
PLAN_TEMPLATE = "Project plan_template_2 (5).docx"
STATUS_TEMPLATE = "Status_Report_2_Translated .docx"
RISK_TEMPLATE = "Risk Assessment_template (5).docx"

# Output files
PLAN_OUT = "REI504M_Group3_Sprint2_Project-Plan_v1.0.docx"
STATUS_OUT = "REI504M_Group3_Sprint2_Status-Report_v1.0.docx"
RISK_OUT = "REI504M_Group3_Sprint2_Risk-Assessment_v1.0.docx"

# Constants
DATE_STR = "15 October 2026"
VERSION_STR = "Version 1.0"
PROJECT_TITLE = "Virtual Forest: Tree Parameter Prediction"
SUBTITLE = "Deep learning on HPC for forest inventory parameters"

COLOR_NAVY = RGBColor(0x1F, 0x4E, 0x79)
COLOR_BLUE = RGBColor(0x2E, 0x75, 0xB6)
COLOR_BODY = RGBColor(0x20, 0x20, 0x20)
COLOR_GREY = RGBColor(0x59, 0x59, 0x59)

def set_cell_background(cell, fill):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), fill)
    tcPr.append(shd)

def set_table_borders(table):
    tbl = table._tbl
    tblPr = tbl.tblPr
    if tblPr is None:
        tblPr = OxmlElement('w:tblPr')
        tbl.insert(0, tblPr)
    
    borders = OxmlElement('w:tblBorders')
    for border_name in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']:
        border = OxmlElement(f'w:{border_name}')
        border.set(qn('w:val'), 'single')
        border.set(qn('w:sz'), '4') # 0.5 pt is 4 eighths of a point
        border.set(qn('w:space'), '0')
        border.set(qn('w:color'), 'BFD3E6')
        borders.append(border)
    tblPr.append(borders)

def setup_styles(doc):
    styles = doc.styles
    
    # Theme font: Segoe UI
    # Note: docx doesn't directly support setting theme font easily, but we set it on Normal
    normal_style = styles['Normal']
    normal_font = normal_style.font
    normal_font.name = 'Segoe UI'
    normal_font.size = Pt(10.5)
    normal_font.color.rgb = COLOR_BODY
    
    normal_format = normal_style.paragraph_format
    normal_format.space_before = Pt(0)
    normal_format.space_after = Pt(7)
    normal_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    normal_format.line_spacing = 1.18
    normal_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # Heading 1
    h1 = styles['Heading 1']
    h1.font.name = 'Segoe UI'
    h1.font.size = Pt(15)
    h1.font.bold = True
    h1.font.color.rgb = COLOR_NAVY
    h1.paragraph_format.space_before = Pt(6)
    h1.paragraph_format.space_after = Pt(3)
    h1.paragraph_format.keep_with_next = True

    # Heading 2
    h2 = styles['Heading 2']
    h2.font.name = 'Segoe UI'
    h2.font.size = Pt(12)
    h2.font.bold = True
    h2.font.color.rgb = COLOR_BLUE

    # Heading 3
    h3 = styles['Heading 3']
    h3.font.name = 'Segoe UI'
    h3.font.size = Pt(10.5)
    h3.font.bold = True
    h3.font.color.rgb = COLOR_NAVY

    # List Bullet
    if 'List Bullet' in styles:
        lb = styles['List Bullet']
    else:
        lb = styles.add_style('List Bullet', WD_STYLE_TYPE.PARAGRAPH)
    lb.font.name = 'Segoe UI'
    lb.font.size = Pt(10.5)
    lb.font.color.rgb = COLOR_BODY
    lb.paragraph_format.space_after = Pt(10)
    lb.paragraph_format.line_spacing = 1.15

    # Caption
    if 'Caption' in styles:
        cap = styles['Caption']
    else:
        cap = styles.add_style('Caption', WD_STYLE_TYPE.PARAGRAPH)
    cap.font.name = 'Segoe UI'
    cap.font.size = Pt(8.5)
    cap.font.italic = True
    cap.font.color.rgb = COLOR_GREY
    cap.paragraph_format.space_before = Pt(4)
    cap.paragraph_format.space_after = Pt(14)
    cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

def create_cover_page(doc, doc_type):
    # Cover page lines
    p = doc.add_paragraph(PROJECT_TITLE)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(160)
    p.paragraph_format.space_after = Pt(6)
    p.runs[0].font.size = Pt(28)
    p.runs[0].font.bold = True
    p.runs[0].font.color.rgb = COLOR_NAVY
    p.runs[0].font.name = 'Segoe UI'

    p = doc.add_paragraph(SUBTITLE)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(0)
    p.runs[0].font.size = Pt(13)
    p.runs[0].font.color.rgb = COLOR_BLUE
    p.runs[0].font.name = 'Segoe UI'

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(10)

    lines = []
    if doc_type == 'plan':
        lines = [
            "Project plan for Sprint 2",
            "Version 1.0",
            "REI504M Cloud Computing and Big Data",
            "University of Iceland",
            "Group 3",
            "Client: Orb ehf"
        ]
    elif doc_type == 'status':
        doc.paragraphs[0].text = "Status Report 2"
        doc.paragraphs[0].runs[0].font.size = Pt(28)
        doc.paragraphs[0].runs[0].font.bold = True
        doc.paragraphs[0].runs[0].font.color.rgb = COLOR_NAVY
        doc.paragraphs[0].runs[0].font.name = 'Segoe UI'
        
        doc.paragraphs[1].text = PROJECT_TITLE
        doc.paragraphs[1].runs[0].font.size = Pt(13)
        doc.paragraphs[1].runs[0].font.color.rgb = COLOR_BLUE
        doc.paragraphs[1].runs[0].font.name = 'Segoe UI'

        lines = [
            "REI504M Cloud Computing and Big Data",
            "University of Iceland",
            "Group 3",
            "Client: Orb ehf",
            "Project manager: Soukaïna Mahboub Mehboub",
            "Period: 25 September to 15 October 2026"
        ]
    elif doc_type == 'risk':
        doc.paragraphs[0].text = "Risk Assessment"
        doc.paragraphs[0].runs[0].font.size = Pt(28)
        doc.paragraphs[0].runs[0].font.bold = True
        doc.paragraphs[0].runs[0].font.color.rgb = COLOR_NAVY
        doc.paragraphs[0].runs[0].font.name = 'Segoe UI'
        
        doc.paragraphs[1].text = PROJECT_TITLE
        doc.paragraphs[1].runs[0].font.size = Pt(13)
        doc.paragraphs[1].runs[0].font.color.rgb = COLOR_BLUE
        doc.paragraphs[1].runs[0].font.name = 'Segoe UI'

        lines = [
            "Sprint 2, Gate 2",
            "Version 1.0",
            "REI504M Cloud Computing and Big Data",
            "University of Iceland",
            "Group 3",
            "Client: Orb ehf"
        ]

    for line in lines:
        p = doc.add_paragraph(line)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(5)
        p.runs[0].font.size = Pt(11.5)
        p.runs[0].font.name = 'Segoe UI'

    p = doc.add_paragraph(DATE_STR)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(80)
    p.runs[0].font.size = Pt(10.5)
    p.runs[0].font.color.rgb = COLOR_GREY
    p.runs[0].font.name = 'Segoe UI'

    doc.add_page_break()

def add_toc(doc):
    p = doc.add_paragraph("Table of contents")
    p.style = doc.styles['Heading 1']
    p.paragraph_format.space_before = Pt(20)
    p.paragraph_format.space_after = Pt(6)
    
    # Placeholder for TOC
    p = doc.add_paragraph("Right-click here and select 'Update Field' in Word to generate TOC.")
    p.style = doc.styles['Normal']
    p.runs[0].font.italic = True
    p.runs[0].font.color.rgb = COLOR_GREY

def setup_page_and_headers(doc, doc_type):
    section = doc.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.left_margin = Cm(2.54)
    section.right_margin = Cm(2.54)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.header_distance = Cm(1.27)
    section.footer_distance = Cm(1.27)
    section.different_first_page_header_footer = True
    
    # Header
    header = section.header
    hp = header.paragraphs[0]
    
    # Custom tab stop for right alignment
    tab_stops = hp.paragraph_format.tab_stops
    tab_stops.add_tab_stop(Cm(15.9))

    if doc_type == 'plan':
        right_text = f"Project plan, Sprint 2  |  {VERSION_STR}  |  {DATE_STR}"
    elif doc_type == 'status':
        right_text = f"Status report 2, Sprint 2  |  {DATE_STR}"
    elif doc_type == 'risk':
        right_text = f"Risk assessment, Sprint 2  |  {VERSION_STR}  |  {DATE_STR}"
    
    hp.text = f"{PROJECT_TITLE}\t{right_text}"
    
    if hp.runs:
        hp.runs[0].font.size = Pt(8)
        hp.runs[0].font.color.rgb = COLOR_NAVY
        hp.runs[0].font.name = 'Segoe UI'
        
        # Style the right part if present in second run, or we may need to split it
        # Actually a tab separates it, let's just clear and rebuild runs
        hp.clear()
        run_left = hp.add_run(f"{PROJECT_TITLE}\t")
        run_left.font.size = Pt(8)
        run_left.font.color.rgb = COLOR_NAVY
        run_left.font.name = 'Segoe UI'
        
        run_right = hp.add_run(right_text)
        run_right.font.size = Pt(8)
        run_right.font.color.rgb = COLOR_GREY
        run_right.font.name = 'Segoe UI'

    # Add bottom border to header paragraph
    pPr = hp._p.get_or_add_pPr()
    pbdr = OxmlElement('w:pBdr')
    bottom = OxmlElement('w:bottom')
    bottom.set(qn('w:val'), 'single')
    bottom.set(qn('w:sz'), '6')
    bottom.set(qn('w:space'), '6')
    bottom.set(qn('w:color'), 'BFD3E6')
    pbdr.append(bottom)
    pPr.append(pbdr)

    # Footer
    footer = section.footer
    fp = footer.paragraphs[0]
    fp.text = "Page X of Y (Update via Word Field)"
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if fp.runs:
        fp.runs[0].font.size = Pt(8.5)
        fp.runs[0].font.color.rgb = COLOR_GREY
        fp.runs[0].font.name = 'Segoe UI'


def extract_and_apply_structure(source_path, target_doc):
    try:
        source_doc = docx.Document(source_path)
    except Exception as e:
        print(f"Could not open {source_path}: {e}")
        return

    table_index = 0

    for element in source_doc.element.body:
        if element.tag.endswith('p'):
            # It's a paragraph
            p = docx.text.paragraph.Paragraph(element, source_doc)
            text = p.text.strip()
            if not text:
                continue
            
            style_name = p.style.name if p.style else ''
            
            new_p = target_doc.add_paragraph(text)
            
            if 'Heading 1' in style_name or 'Title' in style_name:
                new_p.style = target_doc.styles['Heading 1']
            elif 'Heading 2' in style_name:
                new_p.style = target_doc.styles['Heading 2']
            elif 'Heading 3' in style_name:
                new_p.style = target_doc.styles['Heading 3']
            elif 'List' in style_name:
                new_p.style = target_doc.styles['List Bullet']
            else:
                new_p.style = target_doc.styles['Normal']
                
        elif element.tag.endswith('tbl'):
            # It's a table
            tbl = docx.table.Table(element, source_doc)
            new_tbl = target_doc.add_table(rows=0, cols=len(tbl.columns))
            set_table_borders(new_tbl)
            
            for row_idx, row in enumerate(tbl.rows):
                new_row = new_tbl.add_row()
                is_header = (row_idx == 0)
                
                # Alternate body row colors
                fill_color = '1F4E79' if is_header else ('F4F8FC' if row_idx % 2 == 1 else 'FFFFFF')
                
                for col_idx, cell in enumerate(row.cells):
                    try:
                        new_cell = new_row.cells[col_idx]
                        new_cell.text = cell.text.strip()
                        
                        # Formatting
                        for p in new_cell.paragraphs:
                            if p.runs:
                                if is_header:
                                    p.runs[0].font.bold = True
                                    p.runs[0].font.color.rgb = RGBColor(255, 255, 255)
                                p.runs[0].font.size = Pt(9)
                                p.runs[0].font.name = 'Segoe UI'
                            
                            p.paragraph_format.space_before = Pt(3)
                            p.paragraph_format.space_after = Pt(3)
                        
                        set_cell_background(new_cell, fill_color)
                    except IndexError:
                        pass # Merged cells can cause issues
            
            # Caption
            table_index += 1
            cap = target_doc.add_paragraph(f"Table {table_index}. Add a descriptive sentence here.")
            cap.style = target_doc.styles['Caption']

def generate_document(template_path, out_path, doc_type):
    doc = docx.Document()
    setup_page_and_headers(doc, doc_type)
    setup_styles(doc)
    
    # Metadata
    doc.core_properties.author = "Soukaïna Mahboub Mehboub"
    if doc_type == 'plan':
        doc.core_properties.title = f"{PROJECT_TITLE}. Project plan for Sprint 2, {VERSION_STR}"
    elif doc_type == 'status':
        doc.core_properties.title = f"{PROJECT_TITLE}. Status Report 2"
    elif doc_type == 'risk':
        doc.core_properties.title = f"{PROJECT_TITLE}. Risk Assessment, Sprint 2, {VERSION_STR}"

    create_cover_page(doc, doc_type)
    add_toc(doc)
    
    extract_and_apply_structure(template_path, doc)
    
    doc.save(out_path)
    print(f"Generated {out_path}")

if __name__ == "__main__":
    generate_document(PLAN_TEMPLATE, PLAN_OUT, 'plan')
    generate_document(STATUS_TEMPLATE, STATUS_OUT, 'status')
    generate_document(RISK_TEMPLATE, RISK_OUT, 'risk')
    print("Done!")
