---
doc_id: ENG-006
title: API Design Standards
team: engineering
version: "1.5"
effective_date: 2025-10-01
status: active
---

## 1. Versioning
Public APIs are versioned in the URL path, for example /v1/orders. Breaking changes require a new major version and a deprecation period of at least 6 months.

## 2. Pagination
List endpoints use cursor-based pagination with a default page size of 50 and a maximum of 200 items.

## 3. Errors
Errors are returned as RFC 7807 problem details with a stable machine-readable type and a human-readable title. Never include stack traces in responses.

## 4. Rate Limits
Default rate limit is 1,000 requests per minute per API key. Responses include the headers X-RateLimit-Limit and X-RateLimit-Remaining, and throttled requests receive HTTP 429.
