"""
M7 — Enhanced Report Generator with OpenRouter LLM Integration
Production-grade report generation with AI-powered insights
"""
import cv2
import numpy as np
import json
import logging
import time
import base64
import re
import requests
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


class ReportGeneratorEnhanced:
    """
    Production-grade report generator with LLM integration.
    Features:
    1. Structured JSON report
    2. Annotated damage overlay image
    3. AI-powered summary and recommendations
    4. Professional PDF-ready formatting
    """

    def __init__(self, openrouter_api_key: Optional[str] = None):
        self.version = "2.0.0"
        self.api_key = openrouter_api_key
        self.llm_enabled = bool(openrouter_api_key)

        if self.llm_enabled:
            logger.info("Report Generator Enhanced initialized with LLM support")
        else:
            logger.info("Report Generator Enhanced initialized (template-only mode)")

    def generate(
        self,
        image: np.ndarray,
        quality_gate: Dict[str, Any],
        vehicle_id: Dict[str, Any],
        parts: List[Dict],
        damages: List[Dict],
        severity: Dict[str, Any],
        cost_estimate: Dict[str, Any],
        volume_data: Optional[Dict[str, Any]] = None,
        fraud_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generate a complete survey report with AI insights.
        """
        start = time.time()

        # 1. Generate annotated image
        annotated_b64 = self._generate_annotated_image(image, damages, parts, severity)

        # 2. Build structured report
        report = self._build_report(
            quality_gate=quality_gate,
            vehicle_id=vehicle_id,
            parts=parts,
            damages=damages,
            severity=severity,
            cost_estimate=cost_estimate,
            volume_data=volume_data,
        )

        # 3. Generate AI-powered summary and recommendations
        if self.llm_enabled:
            summary, recommendations = self._generate_llm_insights(
                vehicle_id, damages, severity, cost_estimate
            )
        else:
            summary = self._generate_template_summary(
                damages, severity, cost_estimate, vehicle_id
            )
            recommendations = self._generate_template_recommendations(
                damages, severity
            )

        # Calculate rule-based decision and reason
        decision, reason = self._calculate_decision_and_reason(
            quality_gate=quality_gate,
            fraud_data=fraud_data,
            severity=severity,
            cost_estimate=cost_estimate
        )
        recommendation = self._get_recommendation_level(severity, len(damages))

        # 4. Add metadata
        report["summary"] = summary
        report["recommendations"] = recommendations
        report["decision"] = decision
        report["decision_reason"] = reason
        report["metadata"] = {
            "report_id": f"RPT-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "report_version": self.version,
            "llm_enabled": self.llm_enabled,
            "generation_time_ms": round((time.time() - start) * 1000),
        }

        elapsed = round((time.time() - start) * 1000)

        return {
            "report_json": report,
            "annotated_image_b64": annotated_b64,
            "summary_text": summary,
            "recommendations": recommendations,
            "decision": decision,
            "decision_reason": reason,
            "recommendation": recommendation,
            "report_version": self.version,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "inference_time_ms": elapsed,
        }

    def _calculate_decision_and_reason(
        self,
        quality_gate: Dict[str, Any],
        fraud_data: Optional[Dict[str, Any]],
        severity: Dict[str, Any],
        cost_estimate: Dict[str, Any]
    ) -> tuple[str, str]:
        """
        Calculate final claim decision based on a multi-module rules engine.
        Returns: (decision, reason)
        """
        # 1. Quality gate check (M0)
        q_passed = quality_gate.get("passed", quality_gate.get("status") == "passed")
        if not q_passed:
            return "REJECTED", "Image failed M0 quality gate standards (e.g., too blurry or under-exposed)."

        # 2. Fraud detection check (M1)
        if fraud_data:
            fraud_score = fraud_data.get("fraud_score", 0.0)
            if fraud_score > 0.70:
                return "REJECTED", f"High fraud risk detected (score: {fraud_score:.2f}) by M1 Tamper Analyzer."
            elif fraud_score > 0.40:
                return "NEEDS_MANUAL_SURVEY", f"Moderate fraud risk flags (score: {fraud_score:.2f}). Manual validation required."

        # 3. Severity and Cost checks (M4, M6)
        sev_level = severity.get("severity_level", "unknown").lower()
        estimated_cost = cost_estimate.get("adjusted_total", cost_estimate.get("total_cost", 0))

        if sev_level == "totalled":
            return "NEEDS_MANUAL_SURVEY", "Vehicle is assessed as totalled/total loss. Professional surveyor assessment required."
        elif sev_level == "severe":
            return "NEEDS_MANUAL_SURVEY", f"Severe damages detected (estimated repair cost: INR {estimated_cost:,})."
        elif estimated_cost > 50000:
            return "NEEDS_MANUAL_SURVEY", f"Estimated repair cost exceeds auto-approval limit (INR {estimated_cost:,} > INR 50,000)."
        elif sev_level == "moderate":
            return "NEEDS_MANUAL_SURVEY", f"Moderate damage level requires standard physical verification (estimated cost: INR {estimated_cost:,})."

        # 4. Auto-approval eligible (Minor/negligible severity, low cost, no fraud)
        return "APPROVED", f"Fast-track auto-approval eligible. Minor damage severity with low repair estimate (INR {estimated_cost:,})."

    def _generate_annotated_image(
        self,
        image: np.ndarray,
        damages: List[Dict],
        parts: List[Dict],
        severity: Dict[str, Any],
    ) -> str:
        """Generate professional annotated image with damage overlays."""
        annotated = image.copy()
        h, w = annotated.shape[:2]

        # Enhanced color map for damage types
        colors = {
            "dent": (0, 165, 255),       # Orange
            "scratch": (0, 255, 255),     # Yellow
            "crack": (0, 0, 255),         # Red
            "shatter": (128, 0, 128),     # Purple
            "glass shatter": (128, 0, 128),
            "deformation": (255, 0, 255), # Magenta
            "paint_damage": (255, 255, 0),# Cyan
            "glass_damage": (255, 0, 0),  # Blue
            "lamp broken": (0, 128, 255), # Light orange
            "tire flat": (128, 128, 0),   # Olive
        }
        default_color = (128, 128, 128)

        # Severity colors
        severity_colors = {
            "minor": (0, 255, 0),      # Green
            "moderate": (0, 165, 255),  # Orange
            "severe": (0, 0, 255),      # Red
            "totalled": (128, 0, 128),  # Purple
        }

        # Draw damage boxes with enhanced styling
        for i, dmg in enumerate(damages):
            bbox = dmg.get("bounding_box", [])
            if len(bbox) < 4:
                continue

            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            damage_type = dmg.get("damage_type", "unknown")
            dmg_severity = dmg.get("severity", "moderate")
            confidence = dmg.get("confidence", 0)
            part = dmg.get("part", "unknown")

            # Color based on damage type
            color = colors.get(damage_type, default_color)

            # Thickness based on severity
            thickness = 2 if dmg_severity in ["minor", "moderate"] else 3

            # Draw box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            # Draw corner markers for emphasis
            corner_len = 15
            cv2.line(annotated, (x1, y1), (x1 + corner_len, y1), color, thickness + 1)
            cv2.line(annotated, (x1, y1), (x1, y1 + corner_len), color, thickness + 1)
            cv2.line(annotated, (x2, y1), (x2 - corner_len, y1), color, thickness + 1)
            cv2.line(annotated, (x2, y1), (x2, y1 + corner_len), color, thickness + 1)

            # Draw label with background
            label = f"#{i+1} {damage_type}"
            label2 = f"{confidence:.0%} | {part}"

            font_scale = 0.5
            thickness_text = 1

            # Label 1
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness_text)
            cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness_text)

            # Label 2 (below box)
            (tw2, th2), _ = cv2.getTextSize(label2, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, thickness_text)
            cv2.rectangle(annotated, (x1, y2), (x1 + tw2 + 4, y2 + th2 + 8), color, -1)
            cv2.putText(annotated, label2, (x1 + 2, y2 + th2 + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, (255, 255, 255), thickness_text)

        # Draw professional header banner
        severity_level = severity.get("severity_level", "unknown")
        severity_score = severity.get("severity_score", 0)
        severity_color = severity_colors.get(severity_level, (128, 128, 128))

        # Header background
        cv2.rectangle(annotated, (0, 0), (w, 50), (0, 0, 0), -1)

        # Severity indicator
        cv2.rectangle(annotated, (10, 10), (10 + int(severity_score * 200), 30), severity_color, -1)
        cv2.rectangle(annotated, (10, 10), (210, 30), (255, 255, 255), 2)

        # Text
        header_text = f"Damages: {len(damages)} | Severity: {severity_level.upper()} ({severity_score:.2f})"
        cv2.putText(annotated, header_text, (220, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        h, w = annotated.shape[:2]
        if w > 640:
            scale = 640 / w
            annotated = cv2.resize(annotated, (640, int(h * scale)), interpolation=cv2.INTER_AREA)
        _, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return base64.b64encode(buf.tobytes()).decode('utf-8')

    def _build_report(
        self,
        quality_gate: Dict,
        vehicle_id: Dict,
        parts: List[Dict],
        damages: List[Dict],
        severity: Dict,
        cost_estimate: Dict,
        volume_data: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Build comprehensive structured JSON report."""
        return {
            "report_type": "AI Insurance Survey Report",
            "version": self.version,

            "sections": {
                "quality_assessment": {
                    "module": "M0",
                    "title": "Image Quality & PII Masking",
                    "passed": quality_gate.get("passed", quality_gate.get("status") == "passed"),
                    "blur_score": quality_gate.get("blur_score"),
                    "exposure_score": quality_gate.get("exposure_score"),
                    "pii_masked": quality_gate.get("pii_found", False),
                    "faces_detected": quality_gate.get("faces_detected", 0),
                    "plates_detected": quality_gate.get("plates_detected", 0),
                },

                "vehicle_identification": {
                    "module": "M2",
                    "title": "Vehicle Classification",
                    "vehicle_type": vehicle_id.get("vehicle_type") or vehicle_id.get("display_name"),
                    "confidence": vehicle_id.get("confidence"),
                    "raw_class": vehicle_id.get("raw_class"),
                },

                "part_detection": {
                    "module": "M3",
                    "title": "Vehicle Part Segmentation",
                    "parts_detected": len(parts),
                    "parts": [
                        {
                            "name": p.get("name"),
                            "confidence": p.get("confidence"),
                            "criticality": p.get("criticality", "medium"),
                        }
                        for p in parts[:15] if isinstance(p, dict)
                    ],
                },

                "damage_assessment": {
                    "module": "M4",
                    "title": "Damage Detection & Analysis",
                    "total_damages": len(damages),
                    "severity_level": severity.get("severity_level", "unknown"),
                    "severity_score": severity.get("severity_score", 0),
                    "total_area_percentage": severity.get("total_area_percentage", 0),
                    "high_confidence_damages": severity.get("high_confidence_damages", 0),
                    "avg_confidence": severity.get("avg_confidence", 0),
                    "critical_parts_affected": severity.get("critical_parts_affected", []),
                    "damages": [
                        {
                            "id": i + 1,
                            "type": d.get("damage_type"),
                            "severity": d.get("severity"),
                            "part": d.get("part"),
                            "confidence": d.get("confidence"),
                            "area_percentage": d.get("area_percentage"),
                            "bbox_area_pixels": d.get("bbox_area_pixels"),
                        }
                        for i, d in enumerate(damages)
                    ],
                },

                "volume_quantification": {
                    "module": "M5",
                    "title": "Internal Damage Analysis",
                    "enabled": volume_data is not None and volume_data.get("status") == "success",
                    "vehicle_risk": volume_data.get("vehicle_level_internal_damage_risk", 0) if volume_data else 0,
                    "num_damages_analyzed": volume_data.get("num_damages_analyzed", 0) if volume_data else 0,
                    "analyses": volume_data.get("analyses", []) if volume_data else [],
                },

                "cost_estimation": {
                    "module": "M5",
                    "title": "Repair Cost Estimation",
                    "total_cost": cost_estimate.get("adjusted_total", cost_estimate.get("total_cost", 0)),
                    "parts_cost": cost_estimate.get("parts_cost", 0),
                    "labor_cost": cost_estimate.get("labor_cost", 0),
                    "severity_markup": cost_estimate.get("severity_markup", 0),
                    "currency": cost_estimate.get("currency", "INR"),
                    "confidence_level": cost_estimate.get("confidence_level", "medium"),
                    "breakdown": cost_estimate.get("cost_breakdown", []),
                },
            },

            "overall_assessment": {
                "severity_level": severity.get("severity_level", "unknown"),
                "severity_score": severity.get("severity_score", 0),
                "damage_count": len(damages),
                "estimated_cost": cost_estimate.get("adjusted_total", cost_estimate.get("total_cost", 0)),
                "critical_parts": severity.get("critical_parts_affected", []),
                "high_confidence_damages": severity.get("high_confidence_damages", 0),
                "recommendation": self._get_recommendation_level(severity, len(damages)),
            },
        }

    def _generate_llm_insights(
        self,
        vehicle_id: Dict,
        damages: List[Dict],
        severity: Dict,
        cost_estimate: Dict,
    ) -> tuple[str, List[str]]:
        """Generate AI-powered summary and recommendations using OpenRouter."""
        try:
            # Prepare context for LLM
            context = {
                "vehicle_type": vehicle_id.get("vehicle_type", "vehicle"),
                "damage_count": len(damages),
                "damages": [
                    {
                        "type": d.get("damage_type"),
                        "severity": d.get("severity"),
                        "part": d.get("part"),
                        "confidence": f"{d.get('confidence', 0):.0%}",
                    }
                    for d in damages[:10]  # Limit to top 10
                ],
                "severity_level": severity.get("severity_level"),
                "severity_score": severity.get("severity_score"),
                "estimated_cost": cost_estimate.get("adjusted_total", 0),
                "critical_parts": severity.get("critical_parts_affected", []),
            }

            prompt = f"""You are an expert insurance surveyor analyzing a vehicle damage report. Generate a professional summary and recommendations.

Vehicle: {context['vehicle_type']}
Damages Detected: {context['damage_count']}
Severity: {context['severity_level']} ({context['severity_score']:.2f})
Estimated Cost: ₹{context['estimated_cost']:,.0f}

Damages:
{json.dumps(context['damages'], indent=2)}

Critical Parts: {', '.join(context['critical_parts']) if context['critical_parts'] else 'None'}

Generate:
1. A professional 2-3 sentence summary of the damage assessment
2. 3-5 specific recommendations for the insurance adjuster

Format your response as JSON:
{{
  "summary": "...",
  "recommendations": ["...", "...", "..."]
}}"""

            # Call OpenRouter API
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://github.com/insurai",  # Required by OpenRouter
                    "X-Title": "InsurAI Damage Assessment",  # Optional
                },
                json={
                    "model": "google/gemini-3.7-flash",
                    "messages": [
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.3,  # Lower for more consistent output
                    "max_tokens": 1024,
                },
                timeout=30,
            )

            if response.status_code == 200:
                result = response.json()
                content = result["choices"][0]["message"]["content"]

                # Parse JSON response (handle markdown code blocks)
                try:
                    json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', content, re.DOTALL)
                    if json_match:
                        content = json_match.group(1).strip()

                    parsed = json.loads(content)
                    summary = parsed.get("summary", "")
                    recommendations = parsed.get("recommendations", [])

                    logger.info("LLM insights generated successfully")
                    return summary, recommendations
                except (json.JSONDecodeError, AttributeError):
                    logger.warning("Failed to parse LLM JSON response, using template")
                    return self._generate_template_summary(damages, severity, cost_estimate, vehicle_id), \
                           self._generate_template_recommendations(damages, severity)
            else:
                logger.warning(f"OpenRouter API error: {response.status_code} - {response.text}")
                return self._generate_template_summary(damages, severity, cost_estimate, vehicle_id), \
                       self._generate_template_recommendations(damages, severity)

        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return self._generate_template_summary(damages, severity, cost_estimate, vehicle_id), \
                   self._generate_template_recommendations(damages, severity)

    def _generate_template_summary(
        self,
        damages: List[Dict],
        severity: Dict,
        cost_estimate: Dict,
        vehicle_id: Dict,
    ) -> str:
        """Generate template-based summary (fallback)."""
        vehicle_type = (vehicle_id.get("vehicle_type") or
                        vehicle_id.get("display_name") or "vehicle")
        severity_level = severity.get("severity_level", "unknown")
        damage_count = len(damages)

        # Count damage types
        type_counts: Dict[str, int] = {}
        for d in damages:
            dt = d.get("damage_type", "unknown")
            type_counts[dt] = type_counts.get(dt, 0) + 1

        damage_desc = ", ".join(f"{count} {dtype}(s)" for dtype, count in type_counts.items())
        total_cost = cost_estimate.get("adjusted_total", cost_estimate.get("total_cost", 0))

        summary = (
            f"AI-powered damage assessment identified {damage_count} damage(s) on the {vehicle_type}, "
            f"classified as {severity_level} severity. Detected damages include: {damage_desc}. "
            f"Estimated repair cost is ₹{total_cost:,.0f} including parts, labor, and severity markup. "
        )

        critical = severity.get("critical_parts_affected", [])
        if critical:
            summary += f"Critical parts affected: {', '.join(critical)}. "

        summary += "This assessment requires human surveyor verification before claim processing."

        return summary

    def _generate_template_recommendations(
        self,
        damages: List[Dict],
        severity: Dict,
    ) -> List[str]:
        """Generate template-based recommendations (fallback)."""
        recommendations = []

        severity_level = severity.get("severity_level", "unknown")
        damage_count = len(damages)
        critical_parts = severity.get("critical_parts_affected", [])

        # Severity-based recommendations
        if severity_level == "severe" or severity_level == "totalled":
            recommendations.append("Immediate in-person inspection required due to severe damage classification")
            recommendations.append("Consider total loss evaluation if repair costs exceed 75% of vehicle value")
        elif severity_level == "moderate":
            recommendations.append("Schedule detailed surveyor inspection within 48 hours")
            recommendations.append("Verify structural integrity before approving repairs")
        else:
            recommendations.append("Standard claim processing workflow applicable")

        # Critical parts recommendations
        if critical_parts:
            recommendations.append(f"Priority inspection of critical components: {', '.join(critical_parts)}")

        # Damage count recommendations
        if damage_count > 5:
            recommendations.append("Multiple damage points detected - verify incident details and timeline")

        # Confidence-based recommendations
        avg_conf = severity.get("avg_confidence", 0)
        if avg_conf < 0.60:
            recommendations.append("Low detection confidence - manual verification strongly recommended")

        # Always add final recommendation
        recommendations.append("Obtain repair estimates from authorized service centers before claim approval")

        return recommendations[:5]  # Limit to 5 recommendations

    def _get_recommendation_level(self, severity: Dict, damage_count: int) -> str:
        """Get recommendation level based on severity and damage count."""
        severity_level = severity.get("severity_level", "unknown")

        if severity_level == "totalled":
            return "TOTAL_LOSS_EVALUATION"
        elif severity_level == "severe":
            return "IMMEDIATE_INSPECTION_REQUIRED"
        elif severity_level == "moderate" and damage_count > 3:
            return "DETAILED_INSPECTION_RECOMMENDED"
        elif severity_level == "moderate":
            return "STANDARD_INSPECTION"
        else:
            return "FAST_TRACK_ELIGIBLE"
