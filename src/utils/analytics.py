"""Analytics and reporting utilities"""
from typing import Dict, List


def collect_new_relations(results: List[Dict]) -> Dict[str, Dict]:
    """
    Collect all proposed new relations from extraction results.
    
    Returns dict mapping "type_pair::predicate" to aggregated info.
    """
    new_relations = {}
    
    for result in results:
        if "new_relations_proposed" in result:
            for rel in result["new_relations_proposed"]:
                type_pair = rel["type_pair"]
                predicate = rel["predicate"]
                
                key = f"{type_pair}::{predicate}"
                if key not in new_relations:
                    new_relations[key] = {
                        "type_pair": type_pair,
                        "predicate": predicate,
                        "count": 0,
                        "examples": []
                    }
                
                new_relations[key]["count"] += 1
                if len(new_relations[key]["examples"]) < 5:
                    new_relations[key]["examples"].append({
                        "subject": rel["subject"],
                        "object": rel["object"]
                    })
    
    return new_relations