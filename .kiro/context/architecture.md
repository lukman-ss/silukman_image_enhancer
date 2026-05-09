---
name: architecture
type: context
version: 1.0.0
description: Application architecture, design patterns, module structure, data flow, and architectural decisions
status: active
owner: project
---

# ARCHITECTURE

## Style
[e.g. Modular Monolith / Microservices / Serverless]

## Layers
- Presentation: Controllers, route handlers, request/response shaping
- Application: Services, use cases, orchestration logic
- Domain: Entities, business rules, domain events
- Infrastructure: DB access, external APIs, file storage, cache

Layer rule: outer layers depend on inner layers, never the reverse.

## Design Patterns
- [e.g. Repository pattern for data access]
- [e.g. Service layer for business logic]
- [e.g. Factory for object creation]
- [e.g. Observer / Event system for side effects]

## Request Flow
```
Client → Middleware (auth, validation) → Controller → Service → Repository → DB
                                                                           ↓
Client ← Response formatter ← Controller ← Service ←────────────────────────
```

## Module Structure
[Feature-based / Layer-based / Domain-driven]

Each module owns its own: routes, controllers, services, repositories, types.

## API Design
- Style: [RESTful / GraphQL / tRPC]
- Versioning: [e.g. /api/v1/]
- Response format:
```json
{
  "success": true,
  "data": {},
  "message": "string",
  "meta": { "page": 1, "total": 100 }
}
```
- Error format:
```json
{
  "success": false,
  "error": { "code": "VALIDATION_ERROR", "message": "...", "details": [] }
}
```

## Auth Architecture
- Strategy: [e.g. JWT / Session / OAuth2]
- Flow: Login → Issue token → Attach to request → Validate middleware → Check permissions

## Caching Strategy
- Pattern: Cache-Aside
- Invalidation: [e.g. on write, TTL-based]
- Layers: [e.g. query cache, object cache, HTTP cache]

## Queue Architecture
- Use cases: [e.g. emails, report generation, image processing]
- Retry: [e.g. max 3 retries with exponential backoff]
- Dead letter: [e.g. failed jobs moved to dead_letter queue]

## Database Strategy
- [e.g. Single DB with read replica]
- Transactions: managed at service layer
- Migrations: run on deploy, never destructive without backup

## Key Architectural Decisions
| Decision | Reason | Trade-off |
|----------|--------|-----------|
| [e.g. Monolith over microservices] | [Simpler ops for team size] | [Harder to scale independently] |
| [e.g. PostgreSQL] | [ACID, JSON support] | [Heavier than MySQL for simple use] |

## Scalability Notes
- Stateless app servers (session in Redis)
- Horizontal scaling via load balancer
- DB connection pooling enabled
