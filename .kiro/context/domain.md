---
name: domain
type: context
version: 1.0.0
description: Business domain, terminology, user roles, business rules, and critical workflows
status: active
owner: project
---

# BUSINESS DOMAIN

## Domain Area
[e.g. E-commerce / SaaS / Healthcare / Finance / Education]

## Business Model
[e.g. B2C / B2B / Marketplace / Subscription]

## Core Value Proposition
[What problem does this product solve, and for whom]

---

## Core Entities
| Entity | Description |
|--------|-------------|
| [User] | [Application user with authentication] |
| [e.g. Order] | [A purchase transaction] |
| [e.g. Product] | [An item available for sale] |

## Key Statuses
| Entity | Status | Meaning |
|--------|--------|---------|
| [Order] | pending | Awaiting payment |
| [Order] | paid | Payment confirmed |
| [Order] | completed | Fulfilled and closed |
| [Order] | cancelled | Cancelled before fulfillment |

---

## User Roles
| Role | Description | Key Permissions |
|------|-------------|-----------------|
| [Admin] | [Full system access] | [All] |
| [User] | [Standard customer] | [Own data only] |
| [e.g. Manager] | [Manages team resources] | [Team scope] |

---

## Business Rules
- [e.g. An order cannot be cancelled after it has shipped]
- [e.g. A product cannot be sold if stock = 0]
- [e.g. Refunds are only allowed within 7 days of purchase]
- [e.g. A user can only have one active subscription at a time]

## Calculation Rules
- [e.g. Final price = base price - discount + tax]
- [e.g. Commission = sale amount × 0.05]

---

## Critical Workflows

### [e.g. Order Placement]
1. User adds items to cart
2. User proceeds to checkout
3. System validates stock availability
4. User submits payment
5. System confirms payment with gateway
6. Order status set to `paid`
7. Fulfillment process triggered

### [e.g. User Registration]
1. User submits registration form
2. System validates uniqueness of email
3. Account created with `unverified` status
4. Verification email sent
5. User clicks link → status set to `active`

---

## Edge Cases
- [e.g. What happens if payment succeeds but order creation fails → compensating transaction]
- [e.g. Concurrent stock updates → optimistic locking or DB-level constraint]
- [e.g. User deletes account with active orders → soft delete, orders retained]

---

## Financial Rules
- [e.g. All monetary values stored in smallest currency unit (cents)]
- [e.g. Tax calculated server-side, never trusted from client]
- [e.g. Refunds processed via original payment method only]

---

## Notification Rules
| Trigger | Channel | Recipient |
|---------|---------|-----------|
| [Order placed] | [Email] | [Customer] |
| [Payment failed] | [Email + SMS] | [Customer] |
| [New user registered] | [Email] | [Admin] |

---

## Compliance & Privacy
- [e.g. PII must be encrypted at rest]
- [e.g. User data deletion must cascade within 30 days]
- [e.g. Audit log required for all financial transactions]
