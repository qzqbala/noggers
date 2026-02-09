from typing import Dict, Any, List


def map_llm_output_to_actions(llm_json: Dict[str, Any]) -> Dict[str, Any]:
    """Map validated LLM JSON output to a structured action plan.

    Returns a dict with an action summary and a list of actions with
    priority and estimated confidence for downstream systems.
    """
    recommended = llm_json.get('recommended_actions') or []
    confidence = llm_json.get('confidence_level') or 'unknown'
    plant_status = llm_json.get('plant_status') or 'unknown'

    # Simple priority heuristic: high if confidence is high or contains 'immediate' keywords
    def priority_for(item: str, conf: str) -> str:
        low_kw = ('consider', 'monitor', 'observe', 'check')
        high_kw = ('immediate', 'urgent', 'stop', 'remove')
        text = (item or '').lower()
        if any(k in text for k in high_kw):
            return 'high'
        if conf in ('high', 'urgent'):
            return 'high'
        if any(k in text for k in low_kw):
            return 'low'
        return 'medium'

    actions: List[Dict[str, Any]] = []
    for a in recommended:
        actions.append({
            'description': a,
            'priority': priority_for(a, confidence),
            'confidence': confidence,
        })

    followups: List[str] = []
    if plant_status and 'unknown' in plant_status.lower():
        followups.append('Collect close-up images and repeat sensors in 24h')
    if confidence == 'low' or confidence == 'unknown':
        followups.append('Gather more sensor readings and additional images before acting')

    return {
        'plant_status': plant_status,
        'summary': llm_json.get('data_summary') or llm_json.get('explanation') or '',
        'actions': actions,
        'followups': followups,
        'raw': llm_json,
    }
