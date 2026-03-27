"""
PDF Report Generation and Batch Processing
"""
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Image
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from io import BytesIO
from datetime import datetime
import csv
import io


def generate_pdf_report(user_email, history_data, metrics=None, fairness=None, recommendations=None):
    """
    Generate a comprehensive PDF report
    
    Args:
        user_email: User's email
        history_data: List of prediction records
        metrics: Model performance metrics
        fairness: Fairness metrics
        recommendations: Debiasing recommendations
    
    Returns:
        BytesIO object containing PDF
    """
    pdf_buffer = BytesIO()
    doc = SimpleDocTemplate(
        pdf_buffer,
        pagesize=letter,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
    )
    
    story = []
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#3d2a22'),
        spaceAfter=12,
        alignment=TA_CENTER,
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=colors.HexColor('#7e3f2f'),
        spaceAfter=8,
        spaceBefore=12,
    )
    
    # Title
    story.append(Paragraph("HIRING CLASSIFIER REPORT", title_style))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    story.append(Paragraph(f"User: {user_email}", styles['Normal']))
    story.append(Spacer(1, 0.3 * inch))
    
    # Summary Statistics
    if history_data:
        story.append(Paragraph("SUMMARY STATISTICS", heading_style))
        total = len(history_data)
        suitable = sum(1 for h in history_data if h.get("prediction_label") == "Suitable")
        
        summary_data = [
            ["Metric", "Value"],
            ["Total Predictions", str(total)],
            ["Suitable Candidates", f"{suitable} ({suitable*100//total if total > 0 else 0}%)"],
            ["Average Confidence", f"{sum(h.get('confidence', 0) for h in history_data) / total:.2%}"],
            ["Average Bias Score", f"{sum(h.get('bias', 0) for h in history_data) / total:.3f}"],
        ]
        
        summary_table = Table(summary_data, colWidths=[2.5*inch, 2.5*inch])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#c67f39')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f7f2e7')]),
        ]))
        story.append(summary_table)
        story.append(Spacer(1, 0.2 * inch))
    
    # Performance Metrics
    if metrics:
        story.append(Paragraph("MODEL PERFORMANCE METRICS", heading_style))
        metrics_data = [
            ["Metric", "Value"],
            ["Accuracy", f"{metrics.get('accuracy', 0):.2%}"],
            ["Precision", f"{metrics.get('precision', 0):.2%}"],
            ["Recall", f"{metrics.get('recall', 0):.2%}"],
            ["F1-Score", f"{metrics.get('f1', 0):.3f}"],
            ["ROC-AUC", f"{metrics.get('auc_roc', 0):.3f}"],
        ]
        
        metrics_table = Table(metrics_data, colWidths=[2.5*inch, 2.5*inch])
        metrics_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2f6f8f')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.lightblue),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#e6f2ff')]),
        ]))
        story.append(metrics_table)
        story.append(Spacer(1, 0.2 * inch))
    
    # Fairness Metrics
    if fairness and fairness.get("by_group"):
        story.append(Paragraph("FAIRNESS ANALYSIS", heading_style))
        fairness_data = [["Group", "Total", "Selected", "Selection Rate"]]
        
        for gender, data in fairness.get("by_group", {}).items():
            fairness_data.append([
                gender.title(),
                str(data["total"]),
                str(data["selected"]),
                f"{data['rate']:.2%}",
            ])
        
        if len(fairness_data) > 1:
            fairness_table = Table(fairness_data, colWidths=[1.5*inch, 1.3*inch, 1.3*inch, 1.4*inch])
            fairness_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#df7d6c')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 11),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#ffe6e0')),
                ('GRID', (0, 0), (-1, -1), 1, colors.grey),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#fff5f0')]),
            ]))
            story.append(fairness_table)
            story.append(Spacer(1, 0.2 * inch))
    
    # Debiasing Recommendations
    if recommendations:
        story.append(PageBreak())
        story.append(Paragraph("DEBIASING RECOMMENDATIONS", heading_style))
        
        if recommendations:
            for rec in recommendations:
                severity_color = {
                    'critical': '#cc0000',
                    'high': '#ff6600',
                    'medium': '#ffcc00'
                }.get(rec.get('severity', 'medium'), '#ffcc00')
                
                rec_text = f"<font color='{severity_color}'><b>● {rec.get('severity', 'INFO').upper()}: </b></font>{rec.get('message', '')}"
                story.append(Paragraph(rec_text, styles['Normal']))
                story.append(Paragraph(f"<i>Action: {rec.get('action', '')}</i>", styles['Normal']))
                story.append(Spacer(1, 0.15 * inch))
        else:
            story.append(Paragraph("No bias issues detected. Model is performing fairly across groups.", styles['Normal']))
    
    # Recent Predictions Table
    if history_data:
        story.append(PageBreak())
        story.append(Paragraph("RECENT PREDICTIONS", heading_style))
        
        # Show last 10 predictions
        recent = sorted(history_data, key=lambda x: x.get("id", 0), reverse=True)[:10]
        recent_data = [["Candidate Text", "Prediction", "Confidence", "Gender"]]
        
        for item in recent:
            text_preview = item["text"][:40] + "..." if len(item["text"]) > 40 else item["text"]
            recent_data.append([
                text_preview,
                item.get("prediction_label", "Unknown"),
                f"{item.get('confidence', 0):.1%}",
                item.get("gender", "unknown").title(),
            ])
        
        recent_table = Table(recent_data, colWidths=[2.5*inch, 1.3*inch, 1.3*inch, 1.2*inch])
        recent_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#73808f')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('FONTSIZE', (0, 1), (-1, -1), 9),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
            ('BACKGROUND', (0, 1), (-1, -1), colors.lightgrey),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f0f0f0')]),
        ]))
        story.append(recent_table)
    
    doc.build(story)
    pdf_buffer.seek(0)
    return pdf_buffer


def process_batch_csv(csv_file_content, model, vectorizer):
    """
    Process multiple candidates from CSV
    
    Args:
        csv_file_content: File content as string or bytes
        model: Trained model
        vectorizer: TF-IDF vectorizer
    
    Returns:
        List of prediction results and summary stats
    """
    if isinstance(csv_file_content, bytes):
        csv_file_content = csv_file_content.decode('utf-8')
    
    results = []
    reader = csv.DictReader(io.StringIO(csv_file_content))
    
    from bias import detect_gender, compute_bias
    
    if reader.fieldnames is None or 'text' not in [f.lower() for f in reader.fieldnames]:
        return None, "CSV must contain 'text' column"
    
    # Find the text column (case-insensitive)
    text_col = next(f for f in reader.fieldnames if f.lower() == 'text')
    
    genders = []
    for row in reader:
        text = row.get(text_col, "").strip()
        if not text:
            continue
        
        try:
            X = vectorizer.transform([text])
            prediction = model.predict(X)[0]
            confidence = model.predict_proba(X)[0].max()
            gender = detect_gender(text)
            
            genders.append(gender)
            
            results.append({
                "text": text,
                "prediction": prediction,
                "confidence": float(confidence),
                "gender": gender,
            })
        except Exception as e:
            results.append({
                "text": text,
                "error": str(e),
            })
    
    # Compute bias metrics
    bias_metrics = compute_bias(genders) if genders else {}
    
    summary = {
        "total": len(results),
        "successful": len([r for r in results if "error" not in r]),
        "failed": len([r for r in results if "error" in r]),
        "suitable_count": len([r for r in results if "error" not in r and r.get("prediction") in {1, True, "1", "true", "suitable"}]),
        "avg_confidence": sum(r.get("confidence", 0) for r in results if "error" not in r) / len([r for r in results if "error" not in r]) if results else 0,
        "bias_metrics": bias_metrics,
    }
    
    return results, summary
