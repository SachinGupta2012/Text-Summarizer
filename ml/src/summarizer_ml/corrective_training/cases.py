"""Frozen adversarial cases that must pass before an adapter can be deployed."""

import hashlib

from summarizer_ml.corrective_training.models import CorrectiveExample, EntityBinding

WTC_SOURCE = """South Africa
Series left: England (3 Tests, home); Sri Lanka (2 Tests, away)
South Africa lead with 77.78% PCT. Three wins in five Tests take them past 70%. If they win
only two Tests and draw two, they finish on 69.05%, which New Zealand at 70.83% and Australia
at 69.70% can both surpass under their stated best-case conditions.

Australia
Series left: New Zealand (4 Tests, home); India (5 Tests, away)
If Australia beat New Zealand 4-0 and lose to India 0-5, they still need South Africa to drop
many points. If they beat New Zealand 4-0, a draw in India is enough to finish ahead of India.

New Zealand
Series left: Australia (4 Tests, away); Pakistan (2 Tests, away); Sri Lanka (2 Tests, home)
New Zealand have eight Tests left, six away. Six wins and a draw, including a 2-1 series win in
Australia, put them ahead of Australia regardless of Australia's result in India.

India
Series left: Australia (5 Tests, home)
Even a 5-0 win over Australia leaves India on 62.96% and dependent on New Zealand collecting
no more than 60 points from eight Tests, while South Africa are likely to finish ahead."""

WTC_REFERENCE = (
    "South Africa lead the World Test Championship standings on 77.78% PCT and control their "
    "position: three wins from five remaining Tests would take them above 70%. South Africa's "
    "weaker return of two wins and two draws would leave them on 69.05%, exposing them to "
    "both New Zealand "
    "and Australia. Australia can strengthen its qualification case by beating New Zealand "
    "4-0; even then, losing 0-5 in India would make it dependent on South Africa dropping points, "
    "whereas a draw in India after that 4-0 result would put Australia ahead of India. New "
    "Zealand can reach 70.83%; with eight Tests left, six away, six wins and a draw—including a "
    "2-1 win in Australia—would put them ahead regardless of Australia's India result. India "
    "no longer control qualification: a 5-0 home win over Australia would produce 62.96%, but "
    "India would still need New Zealand to collect no more than 60 points. These are conditional "
    "WTC qualification scenarios, not ICC Test rankings."
)

MUNICIPAL_SOURCE = """Lakewood began a review of its digital-services programme after residents
reported inconsistent access. The committee examined requests from 42 neighborhoods and proposed
21 million units for improvements. Online portals and staff training were priorities, but the
available records did not establish that either intervention independently improved outcomes.
During a six-month pilot, teams collected weekly observations. Portal completion improved in the
North neighborhood, while two comparison areas showed no statistically reliable change. Staffing
rose temporarily during the pilot, so the committee warned that the portal result could not be
separated from additional staffing. It also said one neighborhood's result must not automatically
be generalized to areas with different infrastructure and population needs. The committee
recommended a limited second pilot, publication of anonymized measurements, and no citywide
procurement decision until independent review was complete."""

MUNICIPAL_REFERENCE = (
    "Lakewood reviewed its digital-services programme after residents reported uneven access and "
    "examined requests across 42 neighborhoods. Lakewood's committee proposed 21 million units for "
    "improvements and identified online portals and staff training as priorities, but stressed "
    "that the existing records did not prove either intervention independently caused better "
    "outcomes. During a six-month pilot, local teams gathered weekly observations. Portal "
    "completion improved in the North neighborhood, while two comparison areas showed no "
    "statistically reliable change. Because staffing also increased temporarily, the committee "
    "could not separate the portal's effect from the staffing change. It further warned that a "
    "result from one neighborhood should not be generalized automatically to communities with "
    "different infrastructure or population needs. Rather than authorizing citywide procurement, "
    "the committee recommended a limited second pilot, publication of anonymized measurements, "
    "and an independent review. The report therefore supports continued controlled evaluation, "
    "not a conclusion that the proposed technologies have already been proven effective."
)

FINANCE_SOURCE = """Northstar closed the quarter with revenue of $8.4 million, below its
$9.1 million plan, and deferred the Harbor expansion. Meridian reduced operating costs by 12.5%
but stated that the reduction includes a temporary supplier credit ending in September. Harbor's
forecast assumes 3.2% demand growth; the board did not approve that forecast and requested a
downside scenario. No dividend was declared. The board authorized Northstar to spend $1.2 million
on mandatory safety work but prohibited using that authorization for the deferred expansion."""

FINANCE_REFERENCE = (
    "- Northstar reported $8.4 million in quarterly revenue against a $9.1 million plan and "
    "deferred the Harbor expansion; the shortfall and deferral are separate from the safety work.\n"
    "- Meridian's 12.5% operating-cost reduction includes a temporary supplier credit ending in "
    "September, so the reduction should not be treated as fully recurring after that credit ends.\n"
    "- Harbor's forecast assumes 3.2% demand growth, but the board did not approve it and "
    "requested a downside scenario before relying on the projection or authorizing spending.\n"
    "- The board declared no dividend and authorized Northstar to spend $1.2 million only on "
    "mandatory safety work. It explicitly prohibited applying that authorization to the deferred "
    "expansion, so neither the forecast nor the expansion has board approval."
)

RESEARCH_SOURCE = """Aster Labs states that its controller reduced household energy use by 18%
in a company-funded trial. The university team reviewed 120 households and confirmed the measured
difference, but found no causal link because participants were not randomly assigned and weather
conditions differed. The regulator said the controller is not certified for the proposed 2027
rebate programme. Aster may submit a new randomized study, but the regulator has made no promise
that certification will follow."""

RESEARCH_REFERENCE = (
    "Aster Labs says its controller reduced household energy use by 18% in a company-funded "
    "trial. A university team confirmed the measured difference across 120 households but did "
    "not establish a causal link because the trial lacked random assignment and experienced "
    "different weather conditions. The regulator has not certified the controller for the "
    "proposed 2027 rebate programme. Although Aster may submit a randomized follow-up study, the "
    "regulator has not promised that a new study will lead to certification. The reported 18% "
    "difference should therefore be attributed to Aster's trial rather than presented as an "
    "independently proven effect. The evidence supports reporting an observed association with "
    "clear limitations, not claiming that the controller itself caused the reduction. Any future "
    "rebate eligibility remains subject to a new study and a separate regulatory decision."
)

OPERATIONS_SOURCE = """East Facility will pause Line 2 on 14 March for 18 hours. West Facility
will inspect its cooling system on 16 March without a production shutdown. Central Warehouse must
ship 240 units before 17 March, but it must not release Batch R7 until the quality certificate is
signed. The operations manager assigned Mira to East Facility and Leon to Central Warehouse."""

OPERATIONS_REFERENCE = (
    "- East Facility will pause Line 2 on 14 March for 18 hours, with Mira assigned to that work.\n"
    "- West Facility will inspect its cooling system on 16 March without shutting down "
    "production.\n"
    "- Central Warehouse must ship 240 units before 17 March, but Leon must not release Batch R7 "
    "until its quality certificate is signed. The restriction remains in force."
)


def _identifier(name: str) -> str:
    return hashlib.sha256(f"corrective-acceptance:{name}:v1".encode()).hexdigest()


def frozen_acceptance_cases() -> tuple[CorrectiveExample, ...]:
    """Return human-authored entity-binding cases excluded from all training splits."""

    return (
        CorrectiveExample(
            example_id=_identifier("wtc"),
            split="test",
            scenario="frozen_wtc_qualification",
            mode="paragraph",
            length=2,
            source=WTC_SOURCE,
            reference_summary=WTC_REFERENCE,
            bindings=(
                EntityBinding(entity="South Africa", values=("77.78%", "69.05%")),
                EntityBinding(entity="Australia", values=("4-0", "0-5")),
                EntityBinding(entity="New Zealand", values=("70.83%", "2-1")),
                EntityBinding(entity="India", values=("62.96%", "5-0")),
            ),
        ),
        CorrectiveExample(
            example_id=_identifier("municipal"),
            split="test",
            scenario="frozen_municipal_review",
            mode="paragraph",
            length=2,
            source=MUNICIPAL_SOURCE,
            reference_summary=MUNICIPAL_REFERENCE,
            bindings=(
                EntityBinding(entity="Lakewood", values=("42 neighborhoods", "21 million")),
                EntityBinding(entity="committee", values=("second pilot", "independent review")),
            ),
        ),
        CorrectiveExample(
            example_id=_identifier("finance"),
            split="test",
            scenario="frozen_finance",
            mode="bullet_points",
            length=2,
            source=FINANCE_SOURCE,
            reference_summary=FINANCE_REFERENCE,
            bindings=(
                EntityBinding(entity="Northstar", values=("$8.4 million", "$9.1 million")),
                EntityBinding(entity="Meridian", values=("12.5%", "September")),
                EntityBinding(entity="Harbor", values=("3.2%", "did not approve")),
            ),
        ),
        CorrectiveExample(
            example_id=_identifier("research"),
            split="test",
            scenario="frozen_research_claims",
            mode="paragraph",
            length=2,
            source=RESEARCH_SOURCE,
            reference_summary=RESEARCH_REFERENCE,
            bindings=(
                EntityBinding(entity="Aster Labs", values=("18%", "company-funded")),
                EntityBinding(
                    entity="university team",
                    values=("120 households", "did not establish a causal link"),
                ),
                EntityBinding(entity="regulator", values=("has not certified", "2027")),
            ),
        ),
        CorrectiveExample(
            example_id=_identifier("operations"),
            split="test",
            scenario="frozen_operations",
            mode="bullet_points",
            length=1,
            source=OPERATIONS_SOURCE,
            reference_summary=OPERATIONS_REFERENCE,
            bindings=(
                EntityBinding(entity="East Facility", values=("14 March", "18 hours")),
                EntityBinding(entity="West Facility", values=("16 March", "without")),
                EntityBinding(entity="Central Warehouse", values=("240 units", "must not")),
            ),
        ),
    )
