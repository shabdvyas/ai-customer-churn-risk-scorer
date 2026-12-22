"""Score customer churn risk from behavioural signals.

Uses a transparent logistic-style model over recency, usage trend,
support tickets, payment failures and contract type, then proposes
a retention action per risk band. Standard library only.
"""
import math
from dataclasses import dataclass


@dataclass
class Customer:
    name: str
    days_since_login: int
    monthly_sessions: int
    session_trend_pct: float  # change vs previous month
    support_tickets: int
    payment_failures: int
    tenure_months: int
    monthly_spend: float
    contract: str = "monthly"  # monthly | annual


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def risk_factors(customer):
    factors = []
    if customer.days_since_login > 30:
        factors.append(("inactive over 30 days", 1.4))
    elif customer.days_since_login > 14:
        factors.append(("inactive over 14 days", 0.7))
    if customer.session_trend_pct < -40:
        factors.append(("usage collapsed", 1.3))
    elif customer.session_trend_pct < -15:
        factors.append(("usage declining", 0.6))
    if customer.support_tickets >= 4:
        factors.append(("many support tickets", 0.9))
    if customer.payment_failures:
        factors.append(("payment failures",
                        0.8 * customer.payment_failures))
    if customer.tenure_months < 3:
        factors.append(("new customer", 0.5))
    if customer.contract == "annual":
        factors.append(("annual contract (protective)", -1.1))
    if customer.monthly_sessions >= 40:
        factors.append(("power user (protective)", -0.8))
    return factors


def churn_probability(customer):
    logit = -1.6
    logit += customer.days_since_login / 45.0
    logit -= customer.monthly_sessions / 90.0
    logit -= customer.session_trend_pct / 90.0
    for _, weight in risk_factors(customer):
        logit += weight * 0.55
    return round(sigmoid(logit), 3)


def risk_band(probability):
    if probability >= 0.75:
        return "Critical"
    if probability >= 0.5:
        return "High"
    if probability >= 0.3:
        return "Medium"
    return "Low"


def retention_action(customer, probability):
    band = risk_band(probability)
    if band == "Critical":
        return "Personal call + 30% save offer today"
    if band == "High":
        if customer.payment_failures:
            return "Fix payment method, offer grace period"
        return "Send win-back email with feature tour"
    if band == "Medium":
        return "In-app tip and usage digest"
    return "No action; candidate for referral ask"


def expected_revenue_at_risk(customer, probability):
    return round(customer.monthly_spend * probability * 6, 2)


def analyse(customers):
    rows = []
    for customer in customers:
        prob = churn_probability(customer)
        rows.append({
            "name": customer.name, "probability": prob,
            "band": risk_band(prob),
            "action": retention_action(customer, prob),
            "revenue_at_risk_6m": expected_revenue_at_risk(customer, prob),
            "top_factors": [name for name, _ in
                            sorted(risk_factors(customer),
                                   key=lambda f: -f[1])[:2]],
        })
    return sorted(rows, key=lambda r: -r["probability"])


def portfolio_summary(rows):
    total_risk = sum(r["revenue_at_risk_6m"] for r in rows)
    critical = sum(1 for r in rows if r["band"] in ("Critical", "High"))
    return {"customers": len(rows), "high_risk": critical,
            "revenue_at_risk_6m": round(total_risk, 2)}


def main():
    customers = [
        Customer("Acme Studio", 2, 65, 12, 0, 0, 18, 4999, "annual"),
        Customer("Bright Cafe", 48, 4, -62, 5, 2, 5, 1499),
        Customer("City Gym", 18, 22, -20, 2, 0, 9, 2999),
        Customer("Delta Tutors", 6, 38, 5, 1, 0, 2, 999),
        Customer("Echo Salon", 35, 9, -45, 3, 1, 14, 1999),
    ]
    rows = analyse(customers)
    print("Customer Churn Risk Scorer")
    print("=" * 64)
    for row in rows:
        print(f"{row['name']:<14} p={row['probability']:.3f} "
              f"{row['band']:<8} risk6m=Rs{row['revenue_at_risk_6m']}")
        print(f"    factors: {', '.join(row['top_factors']) or 'none'}")
        print(f"    action: {row['action']}")
    summary = portfolio_summary(rows)
    print("\nPortfolio:", summary)


if __name__ == "__main__":
    main()
