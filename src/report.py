"""Build the KV report only after its full experiment matrix has passed checks."""
import argparse
from . import closure,synthesis,review,findings,supplement,regimes,tracebook,addenda,factors,evidence
from .document import Book


def render():
    report=Book()
    primary=findings.study('primary')
    index=evidence.registry()
    synthesis.opening(report,index)
    review.screening(report)
    review.ark_pages(report)
    synthesis.replication_gap(report)
    addenda.release_page(report)
    review.design_pages(report)
    findings.main_effects(report,primary)
    findings.ablations(report,primary)
    synthesis.combination(report,primary,review.table('interaction'),review.table('interaction_choices'))
    factors.page(report)
    findings.fairness(report)
    addenda.fair_page(report)
    supplement.neighbor_page(report)
    supplement.probe_page(report)
    supplement.step_page(report)
    addenda.decision_page(report)
    regimes.load_page(report)
    regimes.shape_page(report)
    regimes.fabric_page(report)
    regimes.size_page(report)
    regimes.full_page(report)
    addenda.fidelity_page(report)
    tracebook.trace_page(report)
    tracebook.cache_page(report)
    tracebook.tie_page(report)
    supplement.coexistence(report)
    regimes.extra_time_page(report)
    regimes.timing_page(report)
    addenda.controller_page(report)
    synthesis.conclusion(report)
    synthesis.archive(report,index)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf',action='store_true')
    args=parser.parse_args()
    closure.check(raw=False)
    render().save('report',pdf=args.pdf,strict=True)
