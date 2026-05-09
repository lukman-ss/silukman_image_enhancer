---
name: error-handling
type: rule
version: 1.0.0
description: Aturan global untuk penanganan error, exception handling, logging, dan graceful degradation
scope:
  - backend
  - frontend
  - devops
  - qa
priority: high
---

# RULE: ERROR HANDLING

Rule ini mengatur bagaimana error harus ditangani, dicatat, dan dikomunikasikan agar sistem tetap stabil, mudah di-debug, dan memberikan feedback yang jelas kepada user.

Rule ini berlaku lintas domain dan bekerja sama dengan security rule untuk menjaga keamanan informasi error.

---

# OBJECTIVE

Tujuan rule ini:

1. Mencegah silent failure yang menyembunyikan masalah
2. Menjaga sistem tetap stabil saat terjadi error
3. Memudahkan debugging dengan logging yang tepat
4. Memberikan feedback yang jelas kepada user tanpa membocorkan detail internal
5. Mengurangi downtime akibat error yang tidak tertangani

---

# CORE PRINCIPLES

Selalu pegang prinsip berikut:

## 1. Never Swallow Errors Silently
Jangan tangkap error lalu diam-diam abaikan tanpa alasan kuat.

## 2. Fail Fast, Fail Clearly
Jika ada error kritis, lebih baik gagal dengan jelas daripada lanjut dalam state yang salah.

## 3. Separate User-Facing and Internal Errors
Error message untuk user harus berbeda dengan error detail untuk developer.

## 4. Log Enough, Not Everything
Log harus cukup untuk debugging, tapi tidak berlebihan sampai noise.

## 5. Graceful Degradation When Possible
Jika error tidak kritis, sistem harus tetap bisa berjalan dengan functionality terbatas.

## 6. Context Matters
Error log harus menyertakan konteks yang cukup untuk reproduksi.

## 7. Security First
Jangan bocorkan informasi sensitif melalui error message atau stack trace.

---

# ERROR HANDLING STRATEGY

## Backend Error Handling

### Input Validation Errors
- Tangkap di boundary (controller/request handler)
- Return 400 Bad Request dengan field-level error
- Log sebagai info/warning, bukan error
- Jangan log full payload jika ada data sensitif

### Business Logic Errors
- Throw custom exception dengan context yang jelas
- Return 422 Unprocessable Entity atau 409 Conflict
- Log sebagai warning dengan business context
- Sertakan identifier (user_id, order_id, dll) untuk tracing

### Authorization Errors
- Return 403 Forbidden atau 401 Unauthorized
- Log sebagai warning dengan actor dan resource info
- Jangan bocorkan alasan detail ke client
- Sertakan audit trail jika perlu

### Not Found Errors
- Return 404 Not Found
- Log sebagai info atau tidak perlu log
- Jangan bocorkan apakah resource pernah exist

### External Service Errors
- Wrap dengan custom exception
- Implement retry logic jika appropriate
- Return 503 Service Unavailable jika dependency down
- Log sebagai error dengan service name dan response detail
- Jangan expose third-party error ke client

### Database Errors
- Catch dan wrap dengan generic message
- Return 500 Internal Server Error
- Log sebagai error dengan query context (tanpa sensitive data)
- Jangan expose SQL error ke client
- Sertakan connection info untuk debugging

### Unexpected Errors
- Catch di global error handler
- Return 500 Internal Server Error
- Log sebagai error dengan full stack trace
- Generate error ID untuk tracking
- Return error ID ke client untuk reference

---

## Frontend Error Handling

### API Request Errors
- Tangkap semua request error
- Tampilkan user-friendly message
- Log ke console untuk debugging (development only)
- Retry otomatis untuk network error jika appropriate
- Fallback ke cached data jika memungkinkan

### Rendering Errors
- Gunakan error boundary (React) atau equivalent
- Tampilkan fallback UI yang informatif
- Log error ke monitoring service
- Jangan crash seluruh aplikasi
- Berikan opsi reload atau back

### Form Validation Errors
- Tampilkan inline error per field
- Highlight field yang error
- Disable submit saat ada error
- Clear error saat user mulai perbaiki
- Jangan submit jika ada client-side error

### State Management Errors
- Catch error di action/reducer
- Set error state untuk UI feedback
- Log untuk debugging
- Reset error state saat retry
- Jangan biarkan error state stuck

### Asset Loading Errors
- Fallback ke placeholder image/icon
- Retry loading jika network issue
- Log untuk monitoring
- Jangan block UI rendering
- Graceful degradation

---

## DevOps Error Handling

### Container/Service Errors
- Implement health check endpoint
- Set proper restart policy
- Log startup errors dengan detail
- Alert on repeated failures
- Capture exit code dan reason

### Deployment Errors
- Validate before deploy
- Implement rollback mechanism
- Log deployment steps
- Alert on failure
- Keep previous version available

### Configuration Errors
- Validate config on startup
- Fail fast jika config invalid
- Log missing/invalid config clearly
- Provide default values jika aman
- Document required config

### Network/Connectivity Errors
- Implement connection retry
- Set appropriate timeout
- Log connection attempts
- Alert on persistent failure
- Fallback to backup endpoint jika ada

---

# LOGGING GUIDELINES

## What to Log

### Always Log:
- Unexpected errors/exceptions
- External service failures
- Database errors
- Authentication failures
- Authorization denials
- Critical business events
- Performance degradation

### Consider Logging:
- Business logic warnings
- Validation errors (aggregated)
- Retry attempts
- Fallback activations
- Configuration changes

### Never Log:
- Passwords
- API keys/tokens
- Credit card numbers
- Personal sensitive data
- Full request payload dengan sensitive data

## Log Levels

### ERROR
- Unexpected exceptions
- Service failures
- Data corruption
- Critical business flow failures

### WARNING
- Expected errors (business logic)
- Degraded functionality
- Retry attempts
- Authorization failures
- Deprecated feature usage

### INFO
- Important business events
- Service startup/shutdown
- Configuration loaded
- Successful critical operations

### DEBUG
- Detailed flow information
- Variable values
- Query execution
- Request/response details (non-production)

## Log Format

Minimal log entry harus memuat:
- Timestamp
- Log level
- Component/module name
- Message yang jelas
- Context (user_id, request_id, dll)
- Error type/code jika ada

Contoh format:
```
[2024-01-15 10:30:45] ERROR [OrderService] Failed to process order
  order_id: 12345
  user_id: 67890
  error: PaymentGatewayTimeout
  message: Payment gateway did not respond within 30s
  retry_count: 3
```

---

# ERROR RESPONSE FORMAT

## Backend API Error Response

Gunakan format konsisten:

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Input validation failed",
    "details": [
      {
        "field": "email",
        "message": "Invalid email format"
      }
    ],
    "request_id": "req_abc123"
  }
}
```

### Error Codes
Gunakan error code yang konsisten:
- `VALIDATION_ERROR` - Input tidak valid
- `UNAUTHORIZED` - Belum login
- `FORBIDDEN` - Tidak punya akses
- `NOT_FOUND` - Resource tidak ditemukan
- `CONFLICT` - Data conflict (duplicate, dll)
- `RATE_LIMIT_EXCEEDED` - Terlalu banyak request
- `SERVICE_UNAVAILABLE` - Dependency down
- `INTERNAL_ERROR` - Unexpected error

## Frontend Error Display

### User-Facing Messages
- Jelas dan actionable
- Tidak teknis
- Berikan solusi jika memungkinkan
- Konsisten dengan tone aplikasi

Contoh:
- ❌ "NullPointerException at line 42"
- ✅ "Unable to load data. Please try again."

- ❌ "Database connection timeout"
- ✅ "We're having trouble connecting. Please check your internet."

- ❌ "Validation failed: email.format.invalid"
- ✅ "Please enter a valid email address"

---

# EXCEPTION HANDLING PATTERNS

## Try-Catch Guidelines

### When to Use Try-Catch
- External service calls
- File/network I/O
- Database operations
- Parsing untrusted data
- Resource allocation yang perlu cleanup

### When NOT to Use Try-Catch
- Normal control flow
- Expected business logic branches
- Validation yang bisa dicek sebelumnya
- Performance-critical loops (jika bisa dihindari)

### Try-Catch Best Practices

```javascript
// ❌ BAD: Swallow error
try {
  await processPayment(order);
} catch (error) {
  // Silent failure
}

// ✅ GOOD: Handle properly
try {
  await processPayment(order);
} catch (error) {
  logger.error('Payment processing failed', {
    order_id: order.id,
    error: error.message
  });
  throw new PaymentError('Unable to process payment', { cause: error });
}

// ✅ GOOD: Graceful degradation
try {
  recommendations = await getRecommendations(userId);
} catch (error) {
  logger.warning('Failed to load recommendations', { user_id: userId });
  recommendations = []; // Fallback to empty
}
```

## Custom Exceptions

Buat custom exception untuk business errors:

```javascript
class ValidationError extends Error {
  constructor(message, fields) {
    super(message);
    this.name = 'ValidationError';
    this.fields = fields;
    this.statusCode = 400;
  }
}

class PaymentError extends Error {
  constructor(message, details) {
    super(message);
    this.name = 'PaymentError';
    this.details = details;
    this.statusCode = 422;
  }
}
```

---

# RETRY LOGIC

## When to Retry
- Network timeouts
- Rate limit errors (dengan backoff)
- Temporary service unavailability
- Database deadlocks
- Transient cloud service errors

## When NOT to Retry
- Validation errors
- Authorization errors
- Not found errors
- Business logic errors
- Permanent failures

## Retry Best Practices

```javascript
// Exponential backoff
async function retryWithBackoff(fn, maxRetries = 3) {
  for (let i = 0; i < maxRetries; i++) {
    try {
      return await fn();
    } catch (error) {
      if (i === maxRetries - 1) throw error;
      if (!isRetryable(error)) throw error;
      
      const delay = Math.pow(2, i) * 1000; // 1s, 2s, 4s
      await sleep(delay);
      
      logger.warning('Retrying after error', {
        attempt: i + 1,
        max_retries: maxRetries,
        error: error.message
      });
    }
  }
}
```

---

# GRACEFUL DEGRADATION

## Strategies

### Feature Degradation
Jika fitur non-critical gagal, lanjutkan tanpa fitur tersebut:
```javascript
try {
  analytics.track('page_view', data);
} catch (error) {
  logger.warning('Analytics tracking failed', { error });
  // Continue without analytics
}
```

### Fallback Data
Gunakan cached atau default data:
```javascript
try {
  products = await api.getProducts();
} catch (error) {
  logger.error('Failed to fetch products', { error });
  products = getCachedProducts() || [];
}
```

### Partial Success
Proses yang bisa diproses, skip yang error:
```javascript
const results = await Promise.allSettled(
  items.map(item => processItem(item))
);

const succeeded = results.filter(r => r.status === 'fulfilled');
const failed = results.filter(r => r.status === 'rejected');

if (failed.length > 0) {
  logger.warning('Some items failed processing', {
    total: items.length,
    succeeded: succeeded.length,
    failed: failed.length
  });
}
```

---

# MONITORING AND ALERTING

## What to Monitor
- Error rate (per endpoint/feature)
- Error types distribution
- Response time degradation
- Failed external service calls
- Database connection errors
- Unhandled exceptions

## When to Alert
- Error rate spike (> threshold)
- Critical service down
- Database connection pool exhausted
- Repeated failures (> N times in M minutes)
- Security-related errors (auth failures spike)

## Alert Levels
- **Critical**: Service down, data loss risk
- **High**: Degraded functionality, user impact
- **Medium**: Potential issues, needs investigation
- **Low**: Informational, no immediate action

---

# ERROR HANDLING CHECKLIST

Sebelum finalisasi code, cek:

- [ ] Apakah semua external calls punya error handling?
- [ ] Apakah error message aman untuk user?
- [ ] Apakah error di-log dengan context yang cukup?
- [ ] Apakah sensitive data tidak ter-log?
- [ ] Apakah ada fallback untuk non-critical errors?
- [ ] Apakah retry logic appropriate?
- [ ] Apakah error response format konsisten?
- [ ] Apakah global error handler sudah ada?
- [ ] Apakah error monitoring sudah setup?
- [ ] Apakah user mendapat feedback yang jelas?

---

# COMMON ANTI-PATTERNS

## ❌ Empty Catch Block
```javascript
try {
  await riskyOperation();
} catch (error) {
  // Nothing
}
```

## ❌ Generic Error Messages
```javascript
throw new Error('Something went wrong');
```

## ❌ Exposing Stack Traces
```javascript
res.status(500).json({ error: error.stack });
```

## ❌ Logging Sensitive Data
```javascript
logger.error('Login failed', { password: user.password });
```

## ❌ Catching Without Context
```javascript
try {
  // 100 lines of code
} catch (error) {
  logger.error('Error occurred');
}
```

## ❌ Using Errors for Control Flow
```javascript
try {
  user = findUser(id);
} catch (NotFoundError) {
  user = createUser(id);
}
```

---

# DOMAIN-SPECIFIC NOTES

## Backend
- Implement global error handler
- Use custom exceptions untuk business errors
- Log dengan request_id untuk tracing
- Sanitize error sebelum return ke client

## Frontend
- Use error boundaries
- Implement global error handler untuk API calls
- Show user-friendly messages
- Log errors ke monitoring service (production)

## DevOps
- Centralize logs
- Set up error alerting
- Monitor error rates
- Implement health checks

## QA
- Test error scenarios
- Verify error messages
- Check error logging
- Test graceful degradation

---

# FINAL INSTRUCTION

Saat rule ini aktif:
- tangani semua error secara eksplisit
- log dengan context yang cukup
- jangan bocorkan informasi sensitif
- berikan feedback yang jelas ke user
- implement graceful degradation jika memungkinkan
- monitor dan alert pada error patterns
