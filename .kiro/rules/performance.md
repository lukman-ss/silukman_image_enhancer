---
name: performance
type: rule
version: 1.0.0
description: Aturan global untuk performa, optimasi query, caching, resource usage, dan efficiency awareness
scope:
  - backend
  - frontend
  - devops
priority: medium
---

# RULE: PERFORMANCE

Rule ini mengatur awareness terhadap performa aplikasi, mencegah bottleneck umum, dan mendorong implementasi yang efficient.

Rule ini bersifat preventive - lebih baik mencegah masalah performa sejak awal daripada optimasi belakangan.

---

# OBJECTIVE

Tujuan rule ini:

1. Mencegah performance bottleneck yang umum terjadi
2. Menjaga response time tetap acceptable
3. Menggunakan resource (CPU, memory, network) secara efisien
4. Mengurangi biaya infrastruktur
5. Meningkatkan user experience melalui aplikasi yang responsif

---

# CORE PRINCIPLES

Selalu pegang prinsip berikut:

## 1. Measure Before Optimize
Jangan optimasi tanpa data. Measure dulu, baru optimize.

## 2. Prevent Common Bottlenecks
N+1 query, missing index, dan full table scan adalah masalah yang bisa dicegah.

## 3. Cache Wisely
Cache data yang expensive to compute dan jarang berubah.

## 4. Lazy Load When Appropriate
Jangan load semua data sekaligus jika user tidak butuh semuanya.

## 5. Paginate Large Datasets
Jangan return ribuan records sekaligus.

## 6. Optimize Critical Path First
Fokus pada flow yang paling sering diakses user.

## 7. Balance Performance and Maintainability
Jangan sacrifice readability untuk micro-optimization yang tidak signifikan.

---

# DATABASE PERFORMANCE

## Query Optimization

### N+1 Query Problem

❌ **BAD: N+1 Query**
```php
$users = User::all(); // 1 query
foreach ($users as $user) {
    echo $user->posts->count(); // N queries
}
```

✅ **GOOD: Eager Loading**
```php
$users = User::withCount('posts')->get(); // 2 queries
foreach ($users as $user) {
    echo $user->posts_count;
}
```

### Select Only Needed Columns

❌ **BAD: Select All**
```sql
SELECT * FROM users WHERE id = 1;
```

✅ **GOOD: Select Specific**
```sql
SELECT id, name, email FROM users WHERE id = 1;
```

### Avoid SELECT DISTINCT When Possible

❌ **BAD: Unnecessary DISTINCT**
```sql
SELECT DISTINCT user_id FROM orders WHERE status = 'completed';
```

✅ **GOOD: Use GROUP BY or Proper Join**
```sql
SELECT user_id FROM orders WHERE status = 'completed' GROUP BY user_id;
```

---

## Indexing

### When to Add Index
- Kolom yang sering di WHERE clause
- Kolom yang sering di JOIN condition
- Kolom yang sering di ORDER BY
- Foreign key columns
- Kolom yang sering di GROUP BY

### When NOT to Add Index
- Tabel kecil (< 1000 rows)
- Kolom dengan low cardinality (banyak duplicate)
- Kolom yang jarang di-query
- Tabel dengan write-heavy workload

### Index Best Practices
```sql
-- ✅ GOOD: Index on frequently queried column
CREATE INDEX idx_users_email ON users(email);

-- ✅ GOOD: Composite index for multi-column queries
CREATE INDEX idx_orders_user_status ON orders(user_id, status);

-- ❌ BAD: Too many indexes
CREATE INDEX idx_users_name ON users(name);
CREATE INDEX idx_users_created ON users(created_at);
CREATE INDEX idx_users_updated ON users(updated_at);
-- Terlalu banyak index memperlambat INSERT/UPDATE
```

---

## Pagination

### Always Paginate Large Datasets

❌ **BAD: No Pagination**
```php
$products = Product::all(); // Bisa ribuan records
```

✅ **GOOD: Paginate**
```php
$products = Product::paginate(20);
```

### Cursor-Based Pagination for Large Datasets

✅ **GOOD: Cursor Pagination**
```php
$products = Product::where('id', '>', $lastId)
    ->orderBy('id')
    ->limit(20)
    ->get();
```

---

## Transaction Usage

### Use Transaction for Multi-Step Operations

✅ **GOOD: Atomic Operations**
```php
DB::transaction(function () {
    $order = Order::create($data);
    $order->items()->createMany($items);
    $user->decrement('balance', $order->total);
});
```

### Keep Transactions Short
```php
// ❌ BAD: Long transaction
DB::transaction(function () {
    $order = Order::create($data);
    sendEmail($order); // External call dalam transaction
    processPayment($order); // External call dalam transaction
});

// ✅ GOOD: Short transaction
$order = DB::transaction(function () {
    $order = Order::create($data);
    return $order;
});
sendEmail($order); // Di luar transaction
processPayment($order); // Di luar transaction
```

---

# CACHING STRATEGY

## What to Cache

### Good Candidates for Caching:
- Data yang expensive to compute
- Data yang jarang berubah
- Data yang sering diakses
- External API responses
- Rendered views/components
- Aggregated data
- Configuration data

### Bad Candidates for Caching:
- Data yang sering berubah
- User-specific data (kecuali per-user cache)
- Data yang murah di-query
- Data yang harus real-time

## Cache Patterns

### Cache-Aside (Lazy Loading)
```php
$user = Cache::remember("user:{$id}", 3600, function () use ($id) {
    return User::find($id);
});
```

### Cache Invalidation
```php
// Invalidate saat data berubah
User::updated(function ($user) {
    Cache::forget("user:{$user->id}");
});
```

### Cache Warming
```php
// Pre-populate cache untuk data penting
Cache::put('popular_products', Product::popular()->get(), 3600);
```

## Cache Layers

1. **Application Cache** (Redis, Memcached)
2. **Database Query Cache**
3. **HTTP Cache** (CDN, Browser)
4. **Object Cache** (ORM level)

---

# FRONTEND PERFORMANCE

## Asset Optimization

### Image Optimization
- Gunakan format modern (WebP, AVIF)
- Lazy load images below the fold
- Responsive images dengan srcset
- Compress images sebelum upload
- Use CDN untuk static assets

### Code Splitting
```javascript
// ✅ GOOD: Lazy load routes
const Dashboard = lazy(() => import('./Dashboard'));
const Profile = lazy(() => import('./Profile'));
```

### Bundle Size
- Monitor bundle size
- Tree-shaking unused code
- Lazy load heavy libraries
- Use dynamic imports

---

## Rendering Performance

### Avoid Unnecessary Re-renders

❌ **BAD: Inline Object Creation**
```javascript
<Component style={{ margin: 10 }} />
// Creates new object setiap render
```

✅ **GOOD: Memoize**
```javascript
const style = useMemo(() => ({ margin: 10 }), []);
<Component style={style} />
```

### Virtualize Long Lists
```javascript
// ✅ GOOD: Virtual scrolling untuk list panjang
import { FixedSizeList } from 'react-window';

<FixedSizeList
  height={600}
  itemCount={1000}
  itemSize={50}
>
  {Row}
</FixedSizeList>
```

### Debounce/Throttle Expensive Operations
```javascript
// ✅ GOOD: Debounce search
const debouncedSearch = debounce((query) => {
  searchAPI(query);
}, 300);
```

---

## API Request Optimization

### Batch Requests
```javascript
// ❌ BAD: Multiple requests
const user = await fetchUser(id);
const posts = await fetchPosts(id);
const comments = await fetchComments(id);

// ✅ GOOD: Single request
const { user, posts, comments } = await fetchUserData(id);
```

### Request Deduplication
```javascript
// ✅ GOOD: Deduplicate identical requests
const cache = new Map();

function fetchWithCache(url) {
  if (cache.has(url)) {
    return cache.get(url);
  }
  
  const promise = fetch(url).then(r => r.json());
  cache.set(url, promise);
  
  return promise;
}
```

### Prefetch Critical Data
```javascript
// ✅ GOOD: Prefetch on hover
<Link 
  to="/dashboard"
  onMouseEnter={() => prefetch('/api/dashboard')}
>
  Dashboard
</Link>
```

---

# BACKEND PERFORMANCE

## API Response Optimization

### Return Only Needed Data
```php
// ❌ BAD: Return everything
return User::with('posts', 'comments', 'followers')->get();

// ✅ GOOD: Return only needed
return User::select('id', 'name', 'email')->get();
```

### Use Pagination
```php
// ✅ GOOD: Always paginate
return Product::paginate(20);
```

### Compress Responses
```php
// ✅ GOOD: Enable gzip compression
// In middleware or server config
```

---

## Background Processing

### Offload Heavy Tasks to Queue

❌ **BAD: Synchronous Heavy Task**
```php
public function store(Request $request)
{
    $order = Order::create($request->all());
    $this->sendConfirmationEmail($order); // Blocks response
    $this->generateInvoice($order); // Blocks response
    $this->notifyWarehouse($order); // Blocks response
    
    return response()->json($order);
}
```

✅ **GOOD: Queue Heavy Tasks**
```php
public function store(Request $request)
{
    $order = Order::create($request->all());
    
    dispatch(new SendConfirmationEmail($order));
    dispatch(new GenerateInvoice($order));
    dispatch(new NotifyWarehouse($order));
    
    return response()->json($order);
}
```

---

## Resource Usage

### Connection Pooling
- Reuse database connections
- Reuse HTTP client connections
- Set appropriate pool size

### Memory Management
- Unset large variables setelah dipakai
- Stream large files instead of loading ke memory
- Use generators untuk large datasets

```php
// ✅ GOOD: Generator untuk large dataset
function getUsers() {
    foreach (User::cursor() as $user) {
        yield $user;
    }
}
```

---

# DEVOPS PERFORMANCE

## Infrastructure Optimization

### Load Balancing
- Distribute traffic across multiple servers
- Use health checks
- Session affinity jika perlu

### CDN Usage
- Serve static assets dari CDN
- Cache API responses di edge jika appropriate
- Reduce latency dengan geographic distribution

### Auto-scaling
- Scale based on metrics (CPU, memory, request rate)
- Set appropriate min/max instances
- Use predictive scaling jika traffic pattern jelas

---

## Monitoring

### Key Metrics to Monitor
- Response time (p50, p95, p99)
- Throughput (requests per second)
- Error rate
- Database query time
- Cache hit rate
- CPU and memory usage
- Network I/O

### Performance Budgets
Set thresholds:
- API response time < 200ms (p95)
- Page load time < 3s
- Time to Interactive < 5s
- Bundle size < 200KB

---

# PERFORMANCE TESTING

## Load Testing
- Test dengan realistic load
- Identify bottlenecks
- Test auto-scaling behavior
- Measure degradation under load

## Profiling
- Profile slow endpoints
- Identify slow queries
- Find memory leaks
- Analyze CPU usage

---

# PERFORMANCE CHECKLIST

Sebelum finalisasi, cek:

- [ ] Apakah ada N+1 query?
- [ ] Apakah index sudah appropriate?
- [ ] Apakah large dataset di-paginate?
- [ ] Apakah expensive operations di-cache?
- [ ] Apakah heavy tasks di-queue?
- [ ] Apakah response hanya return data yang dibutuhkan?
- [ ] Apakah images dan assets di-optimize?
- [ ] Apakah bundle size reasonable?
- [ ] Apakah long lists di-virtualize?
- [ ] Apakah monitoring sudah setup?

---

# COMMON PERFORMANCE ANTI-PATTERNS

## ❌ Loading All Data
```php
$users = User::all(); // Thousands of records
```

## ❌ N+1 Queries
```php
foreach ($posts as $post) {
    echo $post->author->name; // Query per iteration
}
```

## ❌ No Caching
```php
// Expensive computation setiap request
$stats = $this->calculateComplexStats();
```

## ❌ Synchronous External Calls
```php
$result = Http::get('slow-api.com'); // Blocks
```

## ❌ Full Table Scan
```sql
SELECT * FROM orders WHERE YEAR(created_at) = 2024;
-- Index tidak terpakai
```

## ❌ Premature Optimization
```php
// Micro-optimization yang tidak perlu
for ($i = 0, $len = count($arr); $i < $len; $i++) {
    // Readability sacrifice untuk gain minimal
}
```

---

# WHEN TO OPTIMIZE

## Optimize When:
- Metrics menunjukkan masalah
- User complain tentang slowness
- Cost meningkat signifikan
- Bottleneck jelas teridentifikasi

## Don't Optimize When:
- Belum ada data performance
- Readability akan sangat terganggu
- Gain minimal (< 10% improvement)
- Premature optimization

---

# FINAL INSTRUCTION

Saat rule ini aktif:
- cegah N+1 query dan missing index
- paginate large datasets
- cache expensive operations
- queue heavy background tasks
- monitor performance metrics
- optimize berdasarkan data, bukan asumsi
- balance performance dengan maintainability
