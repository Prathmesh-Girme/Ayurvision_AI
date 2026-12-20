import os
from pathlib import Path
from datetime import datetime

class PDFMonographGenerator:
    """
    PDF Generator Service
    Generates a formatted downloadable AyurVision Ayurvedic Plant Monograph PDF.
    """

    def __init__(self, output_dir: Path = None):
        if output_dir is None:
            try:
                from config import REPORTS_DIR
            except ImportError:
                from AyurVision_AI.config import REPORTS_DIR
            output_dir = REPORTS_DIR
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_pdf(self, prediction_data: dict, plant_details: dict = None) -> str:
        """
        Generates PDF report and returns absolute filepath.
        """
        plant_name = prediction_data.get("predicted_class", "Unknown Plant")
        confidence = prediction_data.get("confidence", 0.0)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        filename = f"AyurVision_Monograph_{plant_name.replace(' ', '_')}_{int(datetime.now().timestamp())}.pdf"
        filepath = self.output_dir / filename

        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib import colors

            doc = SimpleDocTemplate(str(filepath), pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
            styles = getSampleStyleSheet()
            
            title_style = ParagraphStyle(
                'TitleStyle',
                parent=styles['Heading1'],
                fontSize=22,
                textColor=colors.HexColor('#1b5e20'),
                alignment=1,
                spaceAfter=15
            )

            heading_style = ParagraphStyle(
                'HeadingStyle',
                parent=styles['Heading2'],
                fontSize=14,
                textColor=colors.HexColor('#2e7d32'),
                spaceBefore=10,
                spaceAfter=6
            )

            normal_style = styles['Normal']

            elements = []

            # Document Title
            elements.append(Paragraph("🌿 AyurVision AI - Botanical Monograph Report", title_style))
            elements.append(Paragraph(f"<b>Generated On:</b> {timestamp}", normal_style))
            elements.append(Spacer(1, 12))

            # Identification Table
            data = [
                ["Identified Plant Species:", plant_name],
                ["ViT Model Confidence:", f"{confidence:.2f}%"],
                ["Verification Status:", "Passed Threshold Check" if confidence >= 70 else "Low Confidence / Review Needed"],
                ["Knowledge Source:", "Ayurvedic Pharmacopoeia of India (API) & WHO Monograph"]
            ]
            t = Table(data, colWidths=[180, 320])
            t.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#e8f5e9')),
                ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor('#1b5e20')),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, -1), 'Helvetica-Bold'),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#a5d6a7')),
            ]))
            elements.append(t)
            elements.append(Spacer(1, 15))

            # Top 5 Breakdown
            elements.append(Paragraph("Candidate Species Probability Breakdown (Top-5)", heading_style))
            top5 = prediction_data.get("top5", [])
            if top5:
                top5_table_data = [["Rank", "Botanical Name", "Confidence Score"]]
                for idx, item in enumerate(top5, 1):
                    top5_table_data.append([str(idx), item.get("display_name", ""), f"{item.get('confidence', 0):.2f}%"])
                
                t_top5 = Table(top5_table_data, colWidths=[50, 300, 150])
                t_top5.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2e7d32')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cccccc')),
                ]))
                elements.append(t_top5)

            elements.append(Spacer(1, 15))
            elements.append(Paragraph("Medical & Botanical Disclaimer", heading_style))
            disclaimer_text = (
                "Disclaimer: AyurVision AI provides Ayurvedic botanical and traditional knowledge "
                "for educational purposes only. It is not a substitute for professional medical advice, "
                "diagnosis, or treatment. Always consult a qualified Ayurvedic physician."
            )
            elements.append(Paragraph(disclaimer_text, normal_style))

            doc.build(elements)
            return str(filepath)

        except Exception as e:
            print(f"[PDFMonographGenerator Warning] ReportLab error ({e}). Generating text/HTML fallback report.")
            txt_filepath = filepath.with_suffix(".html")
            html_content = f"""
            <html>
            <head><title>AyurVision Monograph - {plant_name}</title></head>
            <body style="font-family: Arial, sans-serif; padding: 30px; color: #1b5e20;">
                <h1>🌿 AyurVision AI - Botanical Monograph Report</h1>
                <p><b>Generated On:</b> {timestamp}</p>
                <hr>
                <h2>Identified Species: {plant_name}</h2>
                <p><b>ViT Model Confidence:</b> {confidence:.2f}%</p>
                <p><b>Knowledge Source:</b> Ayurvedic Pharmacopoeia of India (API)</p>
                <hr>
                <p><i>Disclaimer: For educational and botanical research purposes only.</i></p>
            </body>
            </html>
            """
            with open(txt_filepath, "w", encoding="utf-8") as f:
                f.write(html_content)
            return str(txt_filepath)
