"""
Reporting functionality for SecureML.

This module provides tools for generating reports from audit trails and compliance checks,
which can be used to demonstrate compliance with privacy regulations.
"""

import os
import json
import shutil
import datetime
from typing import Any, Dict, List, Optional, Union
import pandas as pd
import jinja2
from markupsafe import Markup
import base64
import matplotlib
# Not pyplot: it can need a display and is not made for use in threads
from matplotlib.figure import Figure
from io import BytesIO
from pathlib import Path

from .compliance import ComplianceReport
from .audit import get_audit_logs

# Default report templates directory
DEFAULT_TEMPLATES_DIR = os.path.join(os.path.dirname(__file__), "templates")

DEFAULT_TEMPLATES = ("compliance_report.html", "audit_report.html", "report_style.css")

# Initialize Jinja2 environment
JINJA_ENV = jinja2.Environment(
    loader=jinja2.FileSystemLoader(DEFAULT_TEMPLATES_DIR),
    autoescape=jinja2.select_autoescape(['html', 'xml'])
)


class ReportGenerator:
    """
    Class for generating compliance and audit reports.
    
    The ReportGenerator class provides methods for creating
    HTML and PDF reports from audit logs and compliance checks.
    """
    
    def __init__(
        self, 
        templates_dir: Optional[str] = None,
        custom_css: Optional[str] = None
    ):
        """
        Initialize a report generator.
        
        Args:
            templates_dir: Directory containing report templates. Default templates that are
                missing there are copied into it. Without it, the templates of the package are used.
            custom_css: Custom CSS for HTML reports
        """
        self.templates_dir = templates_dir or DEFAULT_TEMPLATES_DIR
        self.custom_css = custom_css
        
        # Create a Jinja2 environment
        self.jinja_env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(self.templates_dir),
            autoescape=jinja2.select_autoescape(['html', 'xml'])
        )
        
        # The package already contains the default templates; only other folders need copies
        if templates_dir:
            self._copy_default_templates()
    
    def _copy_default_templates(self) -> None:
        """Copy the default templates that are missing in templates_dir, so that they can be adapted."""
        os.makedirs(self.templates_dir, exist_ok=True)
        for name in DEFAULT_TEMPLATES:
            path = os.path.join(self.templates_dir, name)
            if not os.path.exists(path):
                shutil.copyfile(os.path.join(DEFAULT_TEMPLATES_DIR, name), path)
    
    def _get_css(self) -> str:
        """Get the CSS for the reports."""
        if self.custom_css:
            return self.custom_css
        
        css_path = os.path.join(self.templates_dir, "report_style.css")
        if os.path.exists(css_path):
            with open(css_path, "r", encoding="utf-8") as f:
                return f.read()
        
        return ""
    
    def _generate_compliance_charts(self, report: ComplianceReport) -> Dict[str, str]:
        """
        Generate charts for the compliance report.
        
        Args:
            report: The compliance report
            
        Returns:
            Dictionary of base64-encoded chart images
        """
        charts = {}
        
        # Create a chart for issues by severity
        if report.issues:
            # Count issues by severity
            severity_counts = {"high": 0, "medium": 0, "low": 0}
            for issue in report.issues:
                severity = issue["severity"].lower()
                if severity in severity_counts:
                    severity_counts[severity] += 1
            
            # Create a pie chart
            severity_colors = {"high": '#dc3545', "medium": '#fd7e14', "low": '#6c757d'}
            colors = [severity_colors[k] for k, v in severity_counts.items() if v > 0]
            labels = [f"{k.capitalize()} ({v})" for k, v in severity_counts.items() if v > 0]
            sizes = [v for k, v in severity_counts.items() if v > 0]
            
            if sizes:  # Only create the chart if there's data
                figure = Figure(figsize=(8, 5))
                axes = figure.subplots()
                axes.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=140)
                axes.axis('equal')
                axes.set_title('Issues by Severity')
                
                # Convert to base64
                buffer = BytesIO()
                figure.savefig(buffer, format='png')
                buffer.seek(0)
                charts["issues_by_severity_base64"] = base64.b64encode(buffer.read()).decode('utf-8')
        
        return charts
    
    def _generate_audit_charts(self, logs: List[Dict[str, Any]]) -> Dict[str, str]:
        """
        Generate charts for the audit report.
        
        Args:
            logs: The audit logs
            
        Returns:
            Dictionary of base64-encoded chart images
        """
        charts = {}
        
        if logs:
            # Count events by type
            event_types = {}
            for log in logs:
                event_type = log.get("event_type", "unknown")
                event_types[event_type] = event_types.get(event_type, 0) + 1
            
            # Create a bar chart
            figure = Figure(figsize=(10, 6))
            axes = figure.subplots()
            colors = matplotlib.colormaps["tab10"].colors
            axes.bar(event_types.keys(), event_types.values(), color=colors[:len(event_types)])
            for label in axes.get_xticklabels():
                label.set(rotation=45, ha="right")
            axes.set_title('Events by Type')
            figure.tight_layout()
            
            # Convert to base64
            buffer = BytesIO()
            figure.savefig(buffer, format='png')
            buffer.seek(0)
            charts["events_by_type_base64"] = base64.b64encode(buffer.read()).decode('utf-8')
        
        return charts
    
    def _write_output(self, html: str, output_file: str) -> None:
        """Write a rendered report as HTML, or as PDF if the file name ends with .pdf."""
        if not output_file.endswith(".pdf"):
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(html)
            return
        
        try:
            from weasyprint import HTML
        except ImportError:
            raise ImportError(
                "WeasyPrint is required for PDF generation. "
                "Install it with: pip install weasyprint"
            )
        # Relative links in custom templates are relative to the report
        HTML(string=html, base_url=os.path.dirname(os.path.abspath(output_file))).write_pdf(output_file)
    
    def generate_compliance_report(
        self,
        report: ComplianceReport,
        output_file: str,
        logo_path: Optional[str] = None,
        include_charts: bool = True,
        additional_context: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Generate a compliance report.
        
        Args:
            report: The compliance report
            output_file: Path to write the report to
            logo_path: Path to a logo image
            include_charts: Whether to include charts
            additional_context: Additional context data for the template
        
        Returns:
            Path to the generated report
        """
        # Load the template
        template = self.jinja_env.get_template("compliance_report.html")
        
        # Prepare the context
        context = {
            "report": report,
            "generation_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            # Escaping would break quotes and ">" in the style sheet
            "css": Markup(self._get_css()),
            "charts": {},
            "secureml_version": "0.4.1"
        }
        
        # Add logo if provided
        if logo_path and os.path.exists(logo_path):
            with open(logo_path, "rb") as f:
                logo_base64 = base64.b64encode(f.read()).decode('utf-8')
                context["logo_base64"] = logo_base64
        
        # Generate charts if requested
        if include_charts:
            context["charts"] = self._generate_compliance_charts(report)
        
        # Add additional context
        if additional_context:
            context.update(additional_context)
        
        # Render the template
        html = template.render(**context)
        
        self._write_output(html, output_file)
        
        return output_file
    
    def generate_audit_report(
        self,
        logs: Union[List[Dict[str, Any]], str, Dict[str, Any]],
        output_file: str,
        title: str = "Audit Trail Report",
        logo_path: Optional[str] = None,
        include_charts: bool = True,
        additional_context: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Generate an audit report.
        
        Args:
            logs: The audit logs, operation ID, or operation name
            output_file: Path to write the report to
            title: Title for the report
            logo_path: Path to a logo image
            include_charts: Whether to include charts
            additional_context: Additional context data for the template
        
        Returns:
            Path to the generated report
        """
        # Get logs if string or dict provided
        if isinstance(logs, str):
            # Assume it's an operation ID
            actual_logs = get_audit_logs(operation_id=logs)
        elif isinstance(logs, dict) and not isinstance(logs, list):
            # Assume it has query parameters
            actual_logs = get_audit_logs(**logs)
        else:
            actual_logs = logs
        
        # Sort logs by timestamp
        actual_logs = sorted(actual_logs, key=lambda x: x.get("timestamp", ""))
        
        # Prepare metadata
        metadata = {
            "operation": title
        }
        
        # Extract operation name and regulations from logs if available
        if actual_logs:
            first_log = actual_logs[0]
            if "operation_name" in first_log:
                metadata["operation"] = first_log["operation_name"]
            if "regulations" in first_log:
                metadata["regulations"] = first_log["regulations"]
            
            # Get time range
            if "timestamp" in first_log:
                metadata["start_time"] = first_log["timestamp"]
                metadata["end_time"] = actual_logs[-1].get("timestamp", "")
        
        # Load the template
        template = self.jinja_env.get_template("audit_report.html")
        
        # Prepare the context
        context = {
            "logs": actual_logs,
            "title": title,
            "metadata": metadata,
            "generation_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            # Escaping would break quotes and ">" in the style sheet
            "css": Markup(self._get_css()),
            "charts": {},
            "secureml_version": "0.4.1"
        }
        
        # Add logo if provided
        if logo_path and os.path.exists(logo_path):
            with open(logo_path, "rb") as f:
                logo_base64 = base64.b64encode(f.read()).decode('utf-8')
                context["logo_base64"] = logo_base64
        
        # Generate charts if requested
        if include_charts:
            context["charts"] = self._generate_audit_charts(actual_logs)
        
        # Add additional context
        if additional_context:
            context.update(additional_context)
        
        # Render the template
        html = template.render(**context)
        
        self._write_output(html, output_file)
        
        return output_file


# Enhance the ComplianceReport class to include report generation
def generate_report(
    self,
    output_file: str,
    format: str = "html",
    logo_path: Optional[str] = None,
    include_charts: bool = True
) -> str:
    """
    Generate a report from the compliance check results.
    
    Args:
        output_file: Path to write the report to
        format: Report format ('html' or 'pdf')
        logo_path: Path to a logo image
        include_charts: Whether to include charts in the report
    
    Returns:
        Path to the generated report
    """
    # Determine the output file extension
    if not output_file.endswith(f".{format}"):
        output_file = f"{output_file}.{format}"
    
    # Create a report generator
    generator = ReportGenerator()
    
    # Generate the report
    return generator.generate_compliance_report(
        report=self,
        output_file=output_file,
        logo_path=logo_path,
        include_charts=include_charts
    )

# Add the generate_report method to ComplianceReport
from secureml.compliance import ComplianceReport
ComplianceReport.generate_report = generate_report 