# MHA Framework
# Architecture Frozen — Version 1.1

**تاریخ انتشار:** ۳ دسامبر ۲۰۲۶  
**وضعیت:** Architecture Frozen  
**نسخه مرجع قبلی:** FROZEN — v1.0  
**نسخه جاری:** FROZEN — v1.1

چارچوبی عمومی و توسعه‌پذیر برای اجرای آزمایش‌های الگوریتم‌های فراابتکاری، Benchmark، مسائل مهندسی و Hyperparameter Optimization.

---

## تاریخچه نسخه‌ها

| نسخه | توضیح |
|---|---|
| 1.0 | تثبیت اولیه معماری و قراردادهای چارچوب |
| 1.1 | ارتقای TrialResult Schema، ثبت جهت بهینه‌سازی و تکمیل قراردادهای Convergence Validation |

**قاعده نسخه‌بندی:** این شماره نسخه مربوط به سند معماری است. نسخه Schema هر مدل داده مستقل از نسخه سند معماری تعیین می‌شود.

بنابراین در نسخه 1.1:

- TrialResult Schema = 1.1
- ExperimentResult Schema = 1.0
- Experiment Metadata Schema = 1.0

این سند جایگزین سند v1.0 برای توسعه‌های جدید است؛ اما v1.0 به‌عنوان مرجع تاریخی و قرارداد نسخه قبلی بدون تغییر حفظ می‌شود.

**نکته:** Frozen بودن قراردادها به معنی مشخص‌شدن رفتار مورد انتظار است، نه اینکه تمام جزئیات فنی قبلاً پیاده‌سازی یا آزمایش شده باشند. موارد پیاده‌سازی‌نشده یا آزمون‌نشده نباید به‌عنوان قابلیت تأییدشده معرفی شوند.

---

# ۱. فلسفه و اهداف معماری

## ۱.۱. هدف اصلی

ساخت یک چارچوب عمومی برای آزمایش و مقایسه الگوریتم‌های فراابتکاری که با تغییر الگوریتم، Problem یا نوع آزمایش، نیازی به تغییر هسته چارچوب نداشته باشد.

سه ویژگی اصلی:

1. استقلال الگوریتم‌ها از محیط آزمایش و مدیریت اجرا.
2. جداسازی اجرای آزمایش از ذخیره‌سازی و تحلیل نتایج.
3. قابلیت بازتولید و تحلیل مجدد نتایج، بدون اجرای دوباره الگوریتم.

## ۱.۲. اصول غیرقابل‌مذاکره

- الگوریتم مسئول منطق بهینه‌سازی است.
- Problem مسئول تعریف مسئله و تابع هدف است.
- EvaluationTracker مسئول شمارش FE و ثبت بهترین جواب است.
- Runner مسئول مدیریت اجرای آزمایش است.
- Storage مسئول ذخیره‌سازی استاندارد است.
- Analysis مسئول تحلیل نتایج ذخیره‌شده است.
- Benchmark و HPO محیط‌های مستقل مصرف‌کننده هسته هستند.
- الگوریتم‌های آماده Mealpy بدون کپی یا بازنویسی استفاده می‌شوند.
- الگوریتم‌های پژوهشی با ارث‌بری از `mealpy.Optimizer` اضافه می‌شوند.
- هیچ منطق اختصاصی Feature Selection، Classification یا HPO نباید وارد هسته عمومی شود.

## ۱.۳. رابطه با FS-MHA-2026

قابلیت‌های زیر حفظ می‌شوند:

| قابلیت | تصمیم |
|---|---|
| اجرای چند الگوریتم | حفظ |
| اجرای مستقل چند Trial | حفظ |
| اجرای چند مسئله | حفظ |
| ذخیره Fitness | حفظ |
| ذخیره Convergence | حفظ |
| تحلیل زمان اجرا | حفظ |
| تحلیل آماری | حفظ و توسعه |
| Friedman و Wilcoxon | حفظ |
| Nemenyi و CD Diagram | حفظ |
| نمودارهای مقایسه‌ای | حفظ |
| گزارش Excel | حفظ |
| تحلیل مجدد نتایج قبلی | حفظ |
| ثبت کامل جزئیات اجرا | توسعه |
| استقلال الگوریتم از Runner | بازطراحی |
| پشتیبانی عمومی Benchmark و HPO | توسعه |

مخزن FS-MHA-2026 فقط مرجع طراحی است و تغییر نخواهد کرد.

---

# ۲. ساختار مفهومی آزمایش‌ها

## ۲.۱. تعریف Experiment

هر Experiment شامل موارد زیر است:

- یک الگوریتم و تنظیمات آن
- یک مسئله و تنظیمات آن
- یک بودجه محاسباتی
- مجموعه‌ای از Seedها
- تنظیمات اجرای ترتیبی یا موازی

مثال:

```text
Experiment 1:
    Algorithm = OriginalDE
    Problem = Sphere_10D
    Seeds = [42, 123, 456, 789]

Experiment 2:
    Algorithm = OriginalPSO
    Problem = Sphere_10D
    Seeds = [42, 123, 456, 789]

Experiment 3:
    Algorithm = OriginalDE
    Problem = Rastrigin_10D
    Seeds = [42, 123, 456, 789]
```

هر Experiment مستقل اجرا و ذخیره می‌شود.

## ۲.۲. تعریف Campaign

Campaign مجموعه‌ای از Experimentهای مرتبط است که از یک پروتکل مقایسه مشترک پیروی می‌کنند.

مثال:

```text
Campaign: CEC2022_10D_Comparison

    OriginalDE:
        Sphere_10D
        Rastrigin_10D
        Ackley_10D

    OriginalPSO:
        Sphere_10D
        Rastrigin_10D
        Ackley_10D

    JADE:
        Sphere_10D
        Rastrigin_10D
        Ackley_10D
```

هر ترکیب الگوریتم و مسئله یک Experiment مستقل خواهد بود.

در نسخه اول Campaign یک شناسه مشترک (`campaign_id`) است؛ نیازی به ساخت یک موتور پیچیده مستقل برای مدیریت Campaign نداریم.

---

# ۳. فناوری و وابستگی‌های اصلی

## ۳.۱. فناوری پایه

| مؤلفه | انتخاب |
|---|---|
| زبان | Python 3.11 |
| Optimization Engine | Mealpy 3.0.3 |
| Numerical Computing | NumPy |
| Scientific Computing | SciPy |
| Data Analysis | Pandas |
| Statistical Analysis | SciPy و در صورت نیاز کتابخانه‌های آماری مکمل |
| Visualization | Matplotlib |
| Excel | OpenPyXL |
| Serialization | JSON |
| Parallel Execution | ProcessPoolExecutor |
| Testing | pytest |
| Configuration | JSON در نسخه اول |

نسخه وابستگی‌ها باید در محیط اجرایی تثبیت و ثبت شود.

در نسخه اول از پیچیده‌کردن معماری با پایگاه داده، Docker، Message Broker یا سیستم توزیع‌شده خودداری می‌کنیم.

## ۳.۲. Mealpy Integration

Mealpy موتور اصلی بهینه‌سازی است.

دو گروه الگوریتم داریم:

**گروه اول: الگوریتم‌های آماده**

مانند:

- DE
- PSO
- GA
- GWO
- JADE
- SHADE

این الگوریتم‌ها مستقیماً از Mealpy استفاده می‌شوند.

**گروه دوم: الگوریتم‌های سفارشی**

الگوریتم‌های پژوهشی باید از کلاس زیر ارث‌بری کنند:

```python
mealpy.Optimizer
```

الگوریتم سفارشی باید:

- با ساختار جمعیت و Agentهای Mealpy سازگار باشد.
- از `self.generator` و `self.rng` استفاده کند.
- شمارش FE را از سازوکار Mealpy پیروی کند.
- به Runner، Tracker و Storage وابسته نباشد.
- پارامترهای اختصاصی خود را در Constructor دریافت کند.

هیچ Algorithm Interface موازی با Mealpy ایجاد نمی‌کنیم.

## ۳.۳. تنظیمات اجرای Optimizer

در نسخه اول:

```python
mode = "single"
```

حتی در اجرای موازی، هر Optimizer به‌صورت مستقل و در حالت single اجرا می‌شود.

دلیل: جلوگیری از Nested Parallelism و کنترل دقیق‌تر اجرای Trialها.

---

# ۴. قرارداد Experiment Metadata

این فایل مشخصات ثابت و تنظیمات آزمایش را نگهداری می‌کند.

نام فایل:

```text
experiment.json
```

## ۴.۱. Schema نهایی

```json
{
  "schema_version": "1.0",
  "experiment": {
    "id": "DE_Sphere_10D_Experiment",
    "name": "Differential Evolution on Sphere 10D",
    "description": "Evaluation of OriginalDE on Sphere benchmark",
    "campaign_id": "Sphere_10D_Comparison",
    "created_at": "2026-11-28T10:00:00+00:00"
  },
  "algorithm": {
    "name": "OriginalDE",
    "module": "mealpy.evolutionary_based.DE",
    "class": "OriginalDE",
    "package": {
      "name": "mealpy",
      "version": "3.0.3"
    },
    "parameters": {
      "epoch": 1000,
      "pop_size": 50,
      "wf": 0.7,
      "cr": 0.9
    },
    "source": null
  },
  "problem": {
    "name": "Sphere_10D",
    "category": "benchmark",
    "objective": "Sphere",
    "minmax": "min",
    "dimension": 10,
    "bounds": {
      "lower": -10.0,
      "upper": 10.0
    },
    "metadata": {
      "benchmark_suite": "Custom",
      "function_id": null
    }
  },
  "budget": {
    "type": "function_evaluations",
    "max_fe": 10000,
    "termination_policy": "mealpy_native"
  },
  "trials": {
    "seeds": [42, 123, 456, 789]
  },
  "execution": {
    "mode": "parallel",
    "n_jobs": 2,
    "optimizer_mode": "single"
  },
  "reproducibility": {
    "seed_policy": "per_trial",
    "seed_control": "mealpy_optimizer",
    "rng_policy": "algorithm_dependent",
    "verification": "not_verified"
  },
  "environment": {
    "python": {
      "version": "3.11.0",
      "implementation": "CPython"
    },
    "packages": {
      "mealpy": "3.0.3",
      "numpy": "1.26.0",
      "scipy": "1.16.3"
    },
    "system": {
      "os": "Windows",
      "platform": "Windows-10-10.0.19045-SP0",
      "architecture": "AMD64"
    }
  }
}
```

این نمونه قالب مرجع است. مقادیر واقعی با تنظیمات Experiment جایگزین می‌شوند.

## ۴.۲. تصمیم‌های قطعی Metadata

- Schema نسخه اول Strict است؛ فیلد ناشناخته رد می‌شود.
- `count` برای تعداد Trialها ذخیره نمی‌شود؛ از تعداد Seedها استخراج می‌شود.
- `dimension` از Bounds استخراج می‌شود.
- Bounds می‌تواند اسکالر یا برداری باشد.
- Lower و Upper باید هر دو اسکالر یا هر دو برداری باشند.
- در حالت برداری طول دو آرایه باید برابر Dimension باشد.
- تمام Bounds باید finite باشند.
- Boolean به‌عنوان مقدار عددی Bounds پذیرفته نمی‌شود.
- در تمام ابعاد باید `lower < upper` برقرار باشد.
- `minmax` فقط `min` یا `max` است.
- تابع هدف در نسخه اول تک‌هدفه است.
- `algorithm.parameters` پارامترهای اختصاصی الگوریتم را نگهداری می‌کند.
- `source` اختیاری است؛ برای الگوریتم سفارشی بهتر است شناسه Repository و Commit Hash ثبت شود.
- کد تابع هدف، lambda، Python object و Decoder داخل JSON ذخیره نمی‌شوند.
- `metadata` مسئله می‌تواند اطلاعات اختصاصی Benchmark، Engineering یا HPO را نگهداری کند.

## ۴.۳. اعتبارسنجی Metadata

قبل از شروع هر Trial، موارد زیر باید بررسی شوند:

1. ساختار JSON معتبر باشد.
2. فیلدهای الزامی وجود داشته باشند.
3. فیلد ناشناخته وجود نداشته باشد.
4. Algorithm قابل Resolve باشد.
5. کلاس Algorithm از `mealpy.Optimizer` ارث‌بری کند.
6. نسخه Mealpy با نسخه مورد انتظار سازگار باشد.
7. پارامترهای Algorithm معتبر باشند.
8. Bounds و Dimension معتبر باشند.
9. Problem Factory قابل اجرا باشد.
10. Seedها یکتا و معتبر باشند.
11. تنظیمات Execution معتبر باشند.
12. اجزای موردنیاز Worker قابلیت Serialization داشته باشند.

اگر Metadata یا Algorithm Configuration نامعتبر باشد، Experiment باید پیش از اجرای Trialها متوقف شود.

---

# ۵. قرارداد Algorithm Registry

## مسئولیت

Algorithm Registry تنها مرجع مجاز برای شناسایی و دسترسی به الگوریتم‌ها است.

ساختار مفهومی:

```python
algorithm_config = {
    "class": DE.OriginalDE,
    "params": {
        "epoch": 1000,
        "pop_size": 50,
        "wf": 0.7,
        "cr": 0.9
    }
}
```

Runner فقط کلاس و پارامترها را دریافت می‌کند.

Runner نباید بداند `wf` یا `cr` چه معنایی دارند.

## قواعد Registry

- الگوریتم‌های آماده Mealpy در Registry مجاز تعریف می‌شوند.
- الگوریتم‌های سفارشی با ثبت صریح کلاس اضافه می‌شوند.
- Import آزاد و کنترل‌نشده از مسیر دلخواه ممنوع است.
- کلاس باید از `mealpy.Optimizer` ارث‌بری کند.
- پارامترها باید با Constructor سازگار باشند.
- پارامترهای اجباری باید وجود داشته باشند.
- مقادیر نامعتبر و کلیدهای ناشناخته باید شناسایی شوند.
- کلاس و پارامترها قبل از اجرای Trial اعتبارسنجی شوند.

صرف `inspect.signature` برای اعتبارسنجی کافی نیست؛ به‌خصوص برای Constructorهایی که `**kwargs` دارند.

بنابراین علاوه بر بررسی Signature، در Preflight یک نمونه آزمایشی از Optimizer ساخته می‌شود و بدون اجرای `solve()` کنار گذاشته می‌شود.

این کار باید بدون اجرای تابع هدف و بدون مصرف بودجه FE انجام شود.

---

# ۶. قرارداد Problem

## ۶.۱. کلاس پایه

```python
OptimizationProblem
```

از کلاس زیر ارث‌بری می‌کند:

```python
mealpy.Problem
```

## ۶.۲. مسئولیت

Problem فقط مسئول تعریف مسئله و تابع هدف است.

فیلدهای اصلی:

| فیلد | توضیح |
|---|---|
| `name` | نام مسئله |
| `objective_function` | تابع هدف |
| `bounds` | محدوده متغیرها |
| `minmax` | جهت بهینه‌سازی |
| `dimension` | Dimension استخراجی |
| `metadata` | اطلاعات اختصاصی مسئله |

در نسخه اول:

```python
n_objs = 1
obj_weights = [1.0]
```

برای جلوگیری از اجرای Objective Probe در Mealpy.

## ۶.۳. قرارداد تابع هدف

امضای مفهومی:

```python
objective_function(solution) -> float
```

خروجی باید:

- عددی باشد.
- اسکالر باشد.
- finite باشد.
- با جهت بهینه‌سازی تعریف‌شده سازگار باشد.

اعتبارسنجی خروجی در EvaluationTracker انجام می‌شود، نه در Problem.

## ۶.۴. Problem Factory

برای هر Trial باید یک Problem مستقل ساخته شود.

امضای مفهومی:

```python
problem_factory(trial_context, tracker)
```

Factory مسئول آماده‌سازی وابستگی‌های مسئله است.

مثلاً:

- Benchmark: ساخت تابع هدف و Bounds.
- Engineering: آماده‌سازی مسئله مهندسی.
- HPO: بارگذاری داده و آماده‌سازی Pipeline.

Problem Factory نباید از Runner یا Storage اطلاع داشته باشد.

برای اجرای ProcessPool، Factory و وابستگی‌های لازم باید Pickle-safe باشند.

از Lambda و تابع محلی برای ساخت اجزای Worker اجتناب می‌کنیم.

## ۶.۵. محدوده نسخه اول

- Continuous Optimization
- Single Objective
- Bounds محدود و معتبر
- پشتیبانی از Minimize و Maximize

مسائل چندهدفه، بهینه‌سازی بدون قید به شکل عمومی و الگوریتم‌های باینری هنوز جزء نسخه اول نیستند.

مسائل مهندسی دارای قید می‌توانند در نسخه اول با روش Penalty یا یک Scalar Objective Adapter پشتیبانی شوند.

---

# ۷. قرارداد EvaluationTracker

Tracker مرجع نهایی شمارش و ثبت نتایج تابع هدف است.

## ۷.۱. مسئولیت‌ها

- شمارش Function Evaluation
- اعتبارسنجی خروجی Objective
- نگهداری Best Fitness
- نگهداری Best Solution
- ثبت Convergence
- حفظ آخرین جواب معتبر در صورت وقوع خطا

## ۷.۲. شمارش FE

تصمیم نهایی:

```text
FE Counting Policy = started
```

هر بار شروع فراخوانی Objective، یک FE محسوب می‌شود.

ترتیب:

1. افزایش FE
2. اجرای تابع هدف
3. بررسی نوع خروجی
4. بررسی finite بودن
5. به‌روزرسانی Best
6. ثبت Convergence

اگر تابع هدف Exception ایجاد کند:

- FE افزایش یافته است.
- Convergence ثبت نمی‌شود.
- Best قبلی حفظ می‌شود.
- Exception به لایه بالاتر منتقل می‌شود.

## ۷.۳. Best Solution

مرجع اصلی:

```python
tracker.best_fitness
tracker.best_solution
```

Mealpy Best Agent فقط برای Diagnostic استفاده می‌شود.

## ۷.۴. Convergence

تمام ارزیابی‌های معتبر ثبت می‌شوند.

ساختار:

```json
{
  "fe": 1,
  "best_fitness": 123.45
}
```

Convergence بر اساس FE است، نه Epoch.

هر رکورد Convergence نمایانگر بهترین جواب معتبر شناخته‌شده تا آن FE است.

---

# ۸. قرارداد FE و Termination

بودجه اصلی آزمایش:

```text
Function Evaluations
```

سیاست توقف:

```text
termination_policy = "mealpy_native"
```

در Mealpy 3.0.3:

```python
termination = {
    "max_fe": max_fe
}
```

Mealpy توقف FE را در پایان Epoch بررسی می‌کند؛ بنابراین Actual FE ممکن است از Max FE عبور کند.

مثال:

```text
Requested FE = 103
Actual FE = 120
Overshoot = 17
```

این رفتار پذیرفته شده است.

## فیلدهای ثبت‌شده

```text
requested_fe
actual_fe
internal_fe
```

- Requested FE: بودجه درخواستی
- Actual FE: تعداد فراخوانی‌های آغازشده
- Internal FE: شمارنده Mealpy

Epoch نیز می‌تواند محدودیت جداگانه باشد.

هرکدام از شروط توقف زودتر فعال شود، اجرای Trial خاتمه می‌یابد.

برای آزمایش‌هایی که مقایسه بر مبنای FE دارند، باید مقدار Epoch به‌اندازه‌ای بزرگ باشد که پیش از FE محدودکننده نشود؛ مگر آنکه توقف زودتر بر اساس Epoch عمداً بخشی از پروتکل باشد.

**Strict FE در نسخه اول تضمین نمی‌شود.**

---

# ۹. قرارداد RNG و Reproducibility

## ۹.۱. سیاست Seed

هر Trial Seed مستقل دارد:

```python
seeds = [42, 123, 456, 789]
```

Seed به Optimizer داده می‌شود:

```python
optimizer.solve(
    problem,
    seed=seed,
    mode="single"
)
```

Mealpy دو RNG داخلی دارد:

```python
self.generator
self.rng
```

الگوریتم‌های سفارشی باید از همین RNGها استفاده کنند.

## ۹.۲. محدودیت مهم

Seed یکسان لزوماً جمعیت اولیه یکسان برای همه الگوریتم‌ها ایجاد نمی‌کند.

همچنین تمام الگوریتم‌های آماده Mealpy الزاماً از RNG داخلی Mealpy استفاده نمی‌کنند.

بنابراین:

```json
{
  "seed_policy": "per_trial",
  "seed_control": "mealpy_optimizer",
  "rng_policy": "algorithm_dependent",
  "verification": "not_verified"
}
```

تا زمانی که رفتار بازتولیدپذیری یک الگوریتم عملاً بررسی نشده باشد، نباید آن را `verified` اعلام کنیم.

## ۹.۳. پروتکل مقایسه منصفانه

برای مقایسه الگوریتم‌ها:

- مسائل یکسان
- Dimension یکسان
- Bounds یکسان
- تابع هدف یکسان
- جهت بهینه‌سازی یکسان
- Seedهای متناظر
- بودجه FE یکسان
- شرایط توقف یکسان
- پروتکل Initialization مستند

استفاده از Seed یکسان به معنی Initialization یکسان نیست.

در صورت پشتیبانی الگوریتم‌ها، می‌توان در آزمایش‌های خاص جمعیت اولیه مشترک تعریف کرد؛ اما این قابلیت در نسخه اول اجباری نیست.

---

# ۱۰. قرارداد Parallel Execution

## ۱۰.۱. موتور موازی‌سازی

```python
ProcessPoolExecutor
```

سطح موازی‌سازی:

```text
Trial Level
```

هر Worker یک Trial مستقل را اجرا می‌کند.

## ۱۰.۲. ساختار Worker

هر Worker باید مستقل باشد و اجزای زیر را خودش بسازد:

- Tracker
- Problem
- Optimizer
- Seed Context
- TrialResult

ساختار مفهومی:

```text
ProcessPoolExecutor
    |
    +-- Worker 1
    |      +-- Tracker
    |      +-- Problem
    |      +-- Optimizer
    |      +-- TrialResult
    |
    +-- Worker 2
    |      +-- Tracker
    |      +-- Problem
    |      +-- Optimizer
    |      +-- TrialResult
    |
    +-- Worker 3
           +-- Tracker
           +-- Problem
           +-- Optimizer
           +-- TrialResult
```

## ۱۰.۳. تنظیمات

- `mode="single"` برای Optimizer
- `n_jobs=1` برای اجرای ترتیبی
- `n_jobs>=2` برای اجرای موازی
- جلوگیری از Nested Parallelism
- Problem مستقل برای هر Worker
- هیچ متغیر Global ضروری برای ارتباط Workerها استفاده نشود.

## ۱۰.۴. Failure Isolation

اگر یک Trial شکست بخورد:

- نتیجه آن Trial با وضعیت `failed` ثبت می‌شود.
- سایر Trialها ادامه می‌یابند.
- Experiment فقط در صورت خطای زیرساختی غیرقابل ادامه متوقف می‌شود.

## ۱۰.۵. محدودیت منابع

در نسخه اول:

- تعداد Workerها قابل تنظیم است.
- محدودیت‌های CPU و حافظه باید لحاظ شوند.
- کتابخانه‌های داخلی مانند BLAS نباید به‌صورت ناخواسته Threadهای زیادی ایجاد کنند.
- Parallel Fitness به‌صورت پیش‌فرض فعال نیست.

---

# ۱۱. قرارداد TrialResult

هر Trial یک فایل مستقل دارد:

```text
trial_42.json
```

## ۱۱.۱. نسخه Schema

نسخه جاری TrialResult برابر `1.1` است.

```text
TrialResult Schema = 1.1
```

این تغییر فقط مربوط به TrialResult است و به معنای ارتقای ExperimentResult یا Experiment Metadata نیست.

## ۱۱.۲. Schema رسمی نسخه 1.1

نمونه زیر یک Trial موفق با دو Function Evaluation را نشان می‌دهد:

```json
{
  "schema_version": "1.1",
  "identity": {
    "experiment_id": "DE_Sphere_10D_Experiment",
    "trial_id": "trial_42",
    "seed": 42
  },
  "configuration": {
    "algorithm_name": "OriginalDE",
    "problem_name": "Sphere_10D",
    "minmax": "min"
  },
  "execution": {
    "status": "success",
    "start_timestamp": "2026-11-28T10:00:00+00:00",
    "end_timestamp": "2026-11-28T10:00:10+00:00",
    "runtime": 10.0
  },
  "optimization": {
    "best_fitness": 2.0,
    "best_solution": [1.0, -1.0]
  },
  "budget": {
    "requested_fe": 2,
    "actual_fe": 2,
    "internal_fe": 2
  },
  "convergence": [
    {
      "fe": 1,
      "best_fitness": 5.0
    },
    {
      "fe": 2,
      "best_fitness": 2.0
    }
  ],
  "environment": {
    "python": {
      "version": "3.11.0",
      "implementation": "CPython"
    },
    "packages": {
      "mealpy": "3.0.3",
      "numpy": "1.26.0",
      "scipy": "1.16.3"
    },
    "system": {
      "os": "Windows",
      "platform": "Windows-10-10.0.19045-SP0",
      "architecture": "AMD64"
    }
  },
  "error": null,
  "diagnostics": {
    "tracker_best_fitness": 2.0,
    "mealpy_best_fitness": 2.0,
    "fitness_match": true,
    "solution_match": true
  }
}
```

## ۱۱.۳. وضعیت‌های مجاز

```text
success
failed
cancelled
interrupted
```

## ۱۱.۴. قواعد TrialResult

- `best_fitness` و `best_solution` در Trial موفق الزامی و غیر Null هستند.
- در Trial ناموفق می‌توانند Null باشند.
- اگر جواب معتبر قبلی وجود داشته باشد، حفظ می‌شود.
- `actual_fe` تعداد Objective Callهای آغازشده است.
- `internal_fe` شمارنده Mealpy است.
- Convergence شامل تمام ارزیابی‌های معتبر است.
- Convergence در همان فایل Trial ذخیره می‌شود.
- `error` در Trial موفق Null است.
- Diagnostics اختیاری است.
- Timestamp برای زمان تقویمی است.
- Runtime با ساعت monotonic محاسبه می‌شود.
- `timestamp` عمومی حذف شده است.
- `configuration.minmax` در نسخه 1.1 الزامی است و فقط `min` یا `max` می‌پذیرد.

## ۱۱.۵. سازگاری با نسخه 1.0

TrialResult نسخه 1.0 همچنان باید قابل خواندن و اعتبارسنجی باشد.

تفاوت ساختاری نسخه‌ها:

| فیلد | TrialResult 1.0 | TrialResult 1.1 |
|---|---|---|
| `schema_version` | `1.0` | `1.1` |
| `configuration.algorithm_name` | الزامی | الزامی |
| `configuration.problem_name` | الزامی | الزامی |
| `configuration.minmax` | وجود ندارد | الزامی |

قواعد سازگاری:

1. Validator باید هر دو نسخه 1.0 و 1.1 را پشتیبانی کند.
2. در نسخه 1.0، نبودن `minmax` مجاز است.
3. در نسخه 1.1، نبودن `minmax` خطای اعتبارسنجی است.
4. مقدار `minmax` در نسخه 1.1 باید `min` یا `max` باشد.
5. برای نسخه 1.0 که جهت بهینه‌سازی ثبت نشده است، Validator نباید جهت را حدس بزند.
6. Monotonicity فقط زمانی بررسی می‌شود که جهت بهینه‌سازی به‌صورت معتبر در TrialResult موجود باشد.
7. داده قدیمی نباید هنگام خواندن به‌صورت پنهانی به Schema جدید تبدیل شود.
8. اگر در آینده Migration لازم باشد، باید عملیاتی صریح و مستقل باشد.

## ۱۱.۶. مراحل ثبت خطا

```text
initialization
optimization
finalization
serialization
```

اگر خود ذخیره‌سازی JSON شکست بخورد، ممکن است نتوان همان خطا را داخل همان فایل ثبت کرد.

در این وضعیت خطای Storage باید در گزارش عملیاتی جداگانه ثبت شود و وضعیت Trial تا زمان بازیابی نباید به‌اشتباه موفق اعلام شود.

---

# ۱۲. قرارداد ExperimentResult

فایل:

```text
experiment_result.json
```

مسئولیت آن ثبت وضعیت کلی Experiment و خلاصه نتایج Trialها است.

## ۱۲.۱. نسخه Schema

```text
ExperimentResult Schema = 1.0
```

در معماری v1.1، نسخه ExperimentResult همچنان 1.0 باقی می‌ماند؛ زیرا تغییرات این نسخه به ساختار TrialResult محدود هستند.

## ۱۲.۲. Schema رسمی

```json
{
  "schema_version": "1.0",
  "experiment_id": "DE_Sphere_10D_Experiment",
  "status": "completed",
  "execution_summary": {
    "total_trials": 4,
    "finished_trials": 4,
    "successful_trials": 3,
    "failed_trials": 1,
    "cancelled_trials": 0,
    "interrupted_trials": 0
  },
  "timing": {
    "start_timestamp": "2026-11-28T10:00:00+00:00",
    "end_timestamp": "2026-11-28T10:00:10+00:00",
    "runtime": 10.0
  },
  "trial_results": [
    {
      "trial_id": "trial_42",
      "seed": 42,
      "status": "success",
      "result_file": "trials/trial_42.json"
    },
    {
      "trial_id": "trial_123",
      "seed": 123,
      "status": "failed",
      "result_file": "trials/trial_123.json"
    }
  ],
  "artifacts": {
    "trial_directory": "trials"
  }
}
```

## ۱۲.۳. وضعیت‌های Experiment

```text
created
running
completed
failed
cancelled
interrupted
```

## ۱۲.۴. قواعد مهم

- ExperimentResult هنگام شروع Experiment ایجاد می‌شود.
- بعد از هر Trial به‌روزرسانی می‌شود.
- شمارش Trialها از نتایج واقعی محاسبه می‌شود.
- فایل مرجع نتایج، فایل‌های مستقل Trial هستند.
- ExperimentResult از روی Metadata و Trialها قابل بازسازی است.
- در اجرای موازی، Runtime کل Experiment مستقل از مجموع Runtimeهای Trialها محاسبه می‌شود.
- شکست یک Trial به‌تنهایی Experiment را `failed` نمی‌کند.
- اگر همه Trialها تعیین تکلیف شوند و Experiment به‌صورت کلی لغو یا متوقف نشده باشد، وضعیت آن `completed` خواهد بود.

آمار Fitness در این فایل ذخیره نمی‌شود؛ محاسبه آن بر عهده Analysis است.

---

# ۱۳. قرارداد ResultStore

## مسئولیت

ResultStore مسئول تمام عملیات ذخیره و بازیابی نتایج است.

شامل:

- ایجاد پوشه Experiment
- ذخیره Metadata
- ذخیره TrialResult
- ذخیره ExperimentResult
- بارگذاری نتایج
- بررسی فایل‌های موجود
- بازسازی خلاصه Experiment
- مدیریت خطاهای ذخیره‌سازی

## ۱۳.۱. فرمت

فرمت اصلی:

```text
JSON
```

دلایل:

- خوانا و قابل بررسی دستی است.
- مستقل از الگوریتم است.
- با Python و سایر زبان‌ها سازگار است.
- برای تحلیل مجدد مناسب است.
- امکان اعتبارسنجی ساختاری دارد.

## ۱۳.۲. Atomic Storage

تمام فایل‌های مهم باید به‌صورت اتمیک ذخیره شوند.

روش:

1. نوشتن در فایل موقت در همان پوشه.
2. Flush و در صورت امکان Sync.
3. جایگزینی فایل اصلی با `os.replace`.

هدف: جلوگیری از باقی‌ماندن فایل JSON ناقص در اثر قطع برنامه.

## ۱۳.۳. استقلال فایل‌ها

هر Trial در فایل مستقل ذخیره می‌شود.

Workerها نباید هم‌زمان روی یک فایل مشترک بنویسند.

ترجیح معماری:

- Worker نتیجه Trial را تولید کند.
- نتیجه را به Orchestrator برگرداند.
- Orchestrator ذخیره‌سازی و به‌روزرسانی ExperimentResult را مدیریت کند.

این طراحی احتمال Race Condition را کاهش می‌دهد.

## ۱۳.۴. Recovery

اگر برنامه در میانه Experiment متوقف شود:

- فایل‌های Trial موجود حفظ می‌شوند.
- Trialهای موفق دوباره اجرا نمی‌شوند.
- Trialهای ناموفق طبق سیاست Resume قابل بررسی هستند.
- ExperimentResult از روی فایل‌های موجود بازسازی می‌شود.

در نسخه اول Resume به معنی ادامه مدیریت Trialهای باقی‌مانده است، نه بازسازی دقیق وضعیت داخلی الگوریتم از همان نقطه قطع‌شده.

---

# ۱۴. قرارداد ResultValidator

Validator مسئول کنترل صحت فایل‌های ذخیره‌شده است.

دو سطح اصلی دارد.

## ۱۴.۱. Trial Validation

موارد اعتبارسنجی:

- بررسی Schema
- بررسی نسخه Schema
- بررسی نوع داده‌ها
- بررسی Identity
- بررسی Seed
- بررسی Dimension
- بررسی Fitness
- بررسی Solution
- بررسی FE
- بررسی Convergence
- بررسی وضعیت و خطا
- بررسی جهت Minimize/Maximize، در صورت موجود بودن اطلاعات آن

### ۱۴.۱.۱. پشتیبانی از نسخه‌های Schema

Validator باید نسخه‌های زیر را برای TrialResult پشتیبانی کند:

```text
1.0
1.1
```

ExperimentResult و Experiment Metadata در این نسخه همچنان Schema نسخه 1.0 دارند.

نسخه نامعتبر یا پشتیبانی‌نشده باید با خطای اعتبارسنجی رد شود.

### ۱۴.۱.۲. اعتبارسنجی Configuration

برای TrialResult نسخه 1.0:

```json
{
  "algorithm_name": "OriginalDE",
  "problem_name": "Sphere_10D"
}
```

برای TrialResult نسخه 1.1:

```json
{
  "algorithm_name": "OriginalDE",
  "problem_name": "Sphere_10D",
  "minmax": "min"
}
```

در نسخه 1.1:

- `minmax` الزامی است.
- مقدار آن فقط `min` یا `max` است.
- کلیدهای ناشناخته مجاز نیستند.

### ۱۴.۱.۳. قواعد Convergence

برای Minimize:

\[
f_{best,t} \leq f_{best,t-1}
\]

برای Maximize:

\[
f_{best,t} \geq f_{best,t-1}
\]

بنابراین Best Fitness در طول اجرای معتبر نباید بدتر شود.

برای TrialResult نسخه 1.1، جهت بهینه‌سازی از `configuration.minmax` تعیین می‌شود.

برای TrialResult نسخه 1.0، در صورت نبودن اطلاعات جهت بهینه‌سازی، بررسی Monotonicity انجام نمی‌شود.

Validator نباید جهت را از روی مقادیر Fitness یا روند Convergence حدس بزند.

### ۱۴.۱.۴. قواعد FE و Convergence

قاعده عمومی:

\[
|\text{Convergence}| \leq \text{ActualFE}
\]

برای Trial موفق:

\[
|\text{Convergence}| = \text{ActualFE}
\]

علاوه بر تعداد رکوردها، قواعد زیر برقرار هستند:

- FE هر رکورد باید معتبر باشد.
- FEها باید به‌صورت strictly increasing مرتب شده باشند.
- FE هیچ رکوردی نباید از ActualFE بیشتر باشد.
- هر رکورد Convergence باید Best Fitness معتبر و finite داشته باشد.

برای Trial موفق، توالی FE باید دقیقاً برابر باشد با:

\[
[1,2,\ldots,\text{ActualFE}]
\]

بنابراین وجود فاصله در توالی FE یک Trial موفق مجاز نیست.

برای Trial ناموفق:

- تعداد رکوردهای Convergence می‌تواند کمتر از ActualFE باشد.
- FEها باید strictly increasing باشند.
- FEهای ثبت‌شده می‌توانند فاصله داشته باشند؛ زیرا Objective Call ناموفق FE را افزایش می‌دهد، اما رکورد Convergence ایجاد نمی‌کند.

### ۱۴.۱.۵. سازگاری Best Fitness

در Trial موفق، آخرین مقدار Convergence باید با `optimization.best_fitness` سازگار باشد.

در Trial ناموفق، اگر جواب معتبر قبلی وجود داشته باشد، باید حفظ شود و نباید با مقدار نامعتبر جایگزین شود.

### ۱۴.۱.۶. کنترل Tracker و Mealpy

در حالت عادی:

```text
actual_fe == internal_fe
```

اما اختلاف نباید بدون بررسی باعث حذف نتیجه شود؛ باید به‌عنوان ناسازگاری گزارش شود.

## ۱۴.۲. Experiment Validation

موارد اعتبارسنجی:

- تطبیق Experiment ID
- بررسی تعداد Trialها
- بررسی Seedها
- شناسایی Trialهای تکراری
- شناسایی Trialهای مفقود
- بررسی مسیر فایل‌ها
- کنترل وضعیت کلی Experiment
- تطبیق شمارنده‌ها با Trialهای واقعی

Validator باید خروجی قابل استفاده برای گزارش Audit تولید کند.

---

# ۱۵. قرارداد ExperimentRunner و TrialRunner

این بخش نقطه اتصال قراردادهای قبلی است.

## ۱۵.۱. ExperimentRunner

مسئول مدیریت کل Experiment:

- دریافت Metadata
- اعتبارسنجی اولیه
- ایجاد پوشه نتایج
- Resolve کردن Algorithm
- آماده‌سازی Trialها
- انتخاب Sequential یا Parallel
- مدیریت ProcessPoolExecutor
- جمع‌آوری نتایج
- مدیریت Failure Isolation
- به‌روزرسانی ExperimentResult
- پایان دادن به Experiment

ExperimentRunner نباید وارد منطق تابع هدف یا الگوریتم شود.

## ۱۵.۲. TrialRunner

مسئول اجرای یک Trial مستقل:

1. دریافت Seed و تنظیمات Experiment
2. ایجاد EvaluationTracker
3. ایجاد Problem از طریق Factory
4. ایجاد Optimizer از طریق Registry
5. اجرای `solve()`
6. استخراج نتیجه Tracker
7. مقایسه Diagnostic با Mealpy
8. ایجاد TrialResult
9. تحویل نتیجه به لایه مدیریت اجرا

TrialRunner نباید مسئول تحلیل آماری یا رسم نمودار باشد.

## ۱۵.۳. ترتیب اجرای کل سیستم

```text
Experiment Metadata
        |
        v
Metadata Validation
        |
        v
Algorithm Registry
        |
        v
ExperimentRunner
        |
        +-----------------------+
        |                       |
        v                       v
    TrialRunner             TrialRunner
        |                       |
        v                       v
    Problem Factory         Problem Factory
        |                       |
        v                       v
    EvaluationTracker       EvaluationTracker
        |                       |
        v                       v
    Optimizer               Optimizer
        |                       |
        v                       v
    TrialResult             TrialResult
        |                       |
        +-----------+-----------+
                    |
                    v
                 Storage
                    |
                    v
           ExperimentResult
                    |
                    v
               Validator
                    |
                    v
                Analysis
                    |
                    v
             Reports & Plots
```

---

# ۱۶. قرارداد Analysis

این بخش باید فلسفه تحلیل FS-MHA را حفظ کند: نتایج خام مستقل ذخیره شوند و هر زمان که لازم بود بتوان تحلیل را مجدداً انجام داد.

## ۱۶.۱. اصل استقلال

Analysis نباید الگوریتم را اجرا کند.

ورودی Analysis:

```text
experiment.json
experiment_result.json
trial_*.json
```

خروجی Analysis در پوشه جداگانه ذخیره می‌شود.

## ۱۶.۲. مسئولیت‌ها

| مؤلفه | مسئولیت |
|---|---|
| Result Loader | بارگذاری نتایج |
| Completeness Audit | بررسی کامل بودن نتایج |
| Aggregation | محاسبه آمار توصیفی |
| Statistical Analysis | آزمون‌های آماری |
| Convergence Analysis | تحلیل همگرایی |
| Runtime Analysis | تحلیل زمان اجرا |
| Visualization | رسم نمودارها |
| Reporting | تولید گزارش و Excel |

## ۱۶.۳. آمار توصیفی

برای هر Algorithm و Problem:

- Mean
- Standard Deviation
- Median
- Minimum
- Maximum
- IQR
- Number of Successful Trials
- Number of Failed Trials

در مسائل Minimization:

- Best: کمترین مقدار
- Worst: بیشترین مقدار

در مسائل Maximization:

- Best: بیشترین مقدار
- Worst: کمترین مقدار

آمار جهت‌محور است؛ نباید در تمام مسائل فرض کنیم مقدار کمتر بهتر است.

## ۱۶.۴. تحلیل آماری مقایسه‌ای

بر اساس رویکرد FS-MHA:

- Friedman Test
- Wilcoxon Signed-Rank
- Holm Correction
- Nemenyi Post-hoc
- Critical Difference Diagram
- Pairwise Win/Tie/Loss

نکته روش‌شناختی مهم:

در مقایسه چند الگوریتم روی چند Benchmark، واحد بلوک آماری باید مسئله یا Dataset باشد؛ نه اینکه تمام Trialهای یک مسئله به‌عنوان مسائل مستقل فرض شوند.

رویکرد پیش‌فرض:

1. نتایج Trialها برای هر Algorithm/Problem تجمیع شوند.
2. یک مقدار نماینده، مثلاً Mean یا Median، برای هر ترکیب محاسبه شود.
3. الگوریتم‌ها روی مجموعه مسائل مشترک مقایسه شوند.
4. Friedman روی بلوک‌های مسئله اجرا شود.
5. آزمون‌های پس‌آزمون روی رتبه‌ها یا نتایج زوجی انجام شوند.

اگر تعداد مسائل یا شرایط آماری برای آزمون خاص کافی نباشد، Analysis باید این محدودیت را گزارش کند و نباید نتیجه آماری نامعتبر تولید کند.

همچنین Wilcoxon روی Seedهای متناظر می‌تواند یک تحلیل تکمیلی باشد، اما نباید جایگزین تحلیل روی مجموعه مسائل شود.

## ۱۶.۵. Convergence Analysis

مبنای محور افقی:

```text
Function Evaluations
```

نه Epoch.

امکانات:

- رسم منحنی هر Trial
- Mean Convergence
- Median Convergence
- Standard Deviation یا IQR Band
- مقایسه الگوریتم‌ها
- مقایسه مسائل

برای تجمیع منحنی‌ها، FEها باید روی شبکه مشترک هم‌تراز شوند.

نباید برای یک Trial که زودتر متوقف شده، مقادیر مصنوعی و نامعتبر ساخته شود. محدوده مقایسه باید بر اساس FE مشترک و داده‌های معتبر تعیین شود.

## ۱۶.۶. Runtime Analysis

موارد:

- Mean Runtime
- Standard Deviation
- Median Runtime
- Min/Max Runtime
- مقایسه زمان اجرای الگوریتم‌ها
- مقایسه Sequential و Parallel

Runtime موازی‌سازی معیار سرعت الگوریتم نیست؛ زیرا سربار ProcessPool و سخت‌افزار هم دخیل هستند.

بنابراین زمان الگوریتم و زمان کل Experiment باید از هم متمایز باشند.

## ۱۶.۷. Visualization

نمودارهای نسخه اول:

- Convergence Curves
- Mean Convergence
- Fitness Boxplot
- Fitness Distribution
- Friedman Ranking
- Critical Difference Diagram
- Wilcoxon Heatmap
- Win/Tie/Loss
- Runtime Comparison

## ۱۶.۸. Excel Reporting

مانند FS-MHA، خروجی Excel یکی از قابلیت‌های اصلی چارچوب خواهد بود.

| Sheet | محتوا |
|---|---|
| Experiment Info | مشخصات آزمایش |
| Raw Trials | نتایج خام Trialها |
| Completeness Audit | بررسی کامل بودن |
| Fitness Summary | آمار Fitness |
| Runtime Summary | آمار زمان |
| Friedman | نتیجه آزمون Friedman |
| Wilcoxon | مقایسه زوجی |
| Nemenyi | نتایج پس‌آزمون |
| Rankings | رتبه‌بندی |
| Convergence Summary | خلاصه همگرایی |

Excel خروجی Analysis است، نه منبع اصلی ذخیره نتایج.

---

# ۱۷. قرارداد Benchmark Environment

این محیط مصرف‌کننده هسته عمومی است.

## مسئولیت‌ها

- تعریف Benchmark Function
- تعریف Bounds
- تعریف Dimension
- تعریف Minimize/Maximize
- ثبت اطلاعات Benchmark Suite
- آماده‌سازی Problem
- ثبت اطلاعات مرجع مسئله

نمونه Metadata:

```json
{
  "benchmark_suite": "CEC2022",
  "function_id": 1,
  "dimension": 10,
  "reference_optimum": 0.0
}
```

در صورت استفاده از CEC، نسخه Suite و فایل‌های داده مورد استفاده نیز باید ثبت شوند؛ برای مثال مشخصات Shift یا Rotation و در صورت امکان Hash فایل‌های وابسته.

## سیاست‌ها

- Objective باید در ورودی یک بردار بگیرد و یک مقدار اسکالر بدهد.
- نسخه تابع هدف باید مشخص باشد.
- Benchmarkهای تصادفی باید Seed و سیاست تصادفی خود را مشخص کنند.
- تابع هدف نباید وضعیت پنهان بین فراخوانی‌ها نگهداری کند، مگر آنکه بخشی از تعریف رسمی مسئله باشد.
- اطلاعات Benchmark در هسته عمومی ذخیره نمی‌شود.

---

# ۱۸. قرارداد Engineering Problems

مسائل مهندسی در نسخه اول از همان قرارداد عمومی Problem استفاده می‌کنند.

ویژگی‌ها:

- متغیرهای Continuous
- Bounds اختصاصی
- تابع هدف اسکالر
- Minimize یا Maximize
- امکان اعمال Penalty برای قیود
- ثبت اطلاعات قیود در Metadata

برای نسخه اول، چارچوب از Multi-objective Optimization و مدیریت عمومی Constraints پشتیبانی نمی‌کند.

اگر مسئله مهندسی دارای قیود باشد، روش تبدیل قیود به تابع هدف اسکالر باید در Adapter آن مسئله تعریف و مستند شود.

این محدودیت از پیچیده‌شدن هسته جلوگیری می‌کند.

---

# ۱۹. قرارداد HPO Environment

HPO یک محیط مستقل است که از هسته عمومی بهینه‌سازی استفاده می‌کند.

## ۱۹.۱. فضای تصمیم

بردار تصمیم پیوسته در بازه:

\[
x \in [0,1]^D
\]

این بردار به Hyperparameterها Decode می‌شود.

## ۱۹.۲. Decoder

پشتیبانی از:

- Continuous
- Integer
- Categorical

Decoder در لایه HPO قرار می‌گیرد، نه در OptimizationProblem عمومی.

## ۱۹.۳. Pipeline

HPO مسئول ساخت Pipeline است.

ویژگی‌ها:

- Dataset مشخص
- Model مشخص
- Hyperparameter Space
- Cross Validation
- Metric
- Random State
- Preprocessing Pipeline

## ۱۹.۴. جلوگیری از Data Leakage

این قرارداد الزامی است:

- Preprocessing باید داخل Pipeline باشد.
- Fit کردن Preprocessor باید داخل هر Fold انجام شود.
- Validation/Test نباید در Fit مرحله آموزش دخالت کند.
- Foldها باید بین الگوریتم‌های مقایسه‌شونده ثابت باشند.
- Splitها باید با Seed مشخص تولید شوند.
- Test نهایی در صورت وجود، فقط بعد از انتخاب بهترین Configuration استفاده شود.

## ۱۹.۵. خروجی HPO

Best Solution عمومی همچنان بردار نرمال‌شده است.

اطلاعات Decodeشده مانند بهترین Hyperparameterها و جزئیات Metricها می‌توانند در `diagnostics` یا گزارش اختصاصی HPO ثبت شوند.

هسته عمومی نباید فیلدهایی مانند `best_model` یا `best_classifier` داشته باشد.

---

# ۲۰. قرارداد Configuration Management

در نسخه اول تنظیمات آزمایش از JSON خوانده می‌شوند.

سه سطح تنظیمات داریم:

| سطح | محتوا |
|---|---|
| Experiment | تنظیمات اصلی آزمایش |
| Algorithm | پارامترهای اختصاصی الگوریتم |
| Environment | تنظیمات Benchmark/HPO/Engineering |

قواعد:

- تنظیمات باید قبل از اجرا اعتبارسنجی شوند.
- تنظیمات Experiment پس از شروع اجرا Immutable هستند.
- تغییر Seed، Bounds، Algorithm Parameters یا Budget به معنی Experiment جدید است.
- مقادیر باید JSON-compatible باشند.
- تنظیمات پیش‌فرض باید محدود و مستند باشند.
- تنظیمات مخفی و پراکنده در چند فایل Python ممنوع است.

---

# ۲۱. قرارداد Environment Management

برای بازتولیدپذیری:

- نسخه Python ثبت شود.
- نسخه کتابخانه‌های اصلی ثبت شود.
- سیستم‌عامل و Architecture ثبت شود.
- نسخه Mealpy ثبت شود.
- Worker Environment در TrialResult ثبت شود.
- Environment اصلی در Experiment Metadata ثبت شود.
- تفاوت محیط اصلی و محیط Worker باید قابل تشخیص باشد.

در نسخه اول نیازی به ساخت سیستم مجزای مدیریت محیط‌های مجازی نداریم؛ اما فایل وابستگی‌ها باید نسخه‌های تثبیت‌شده داشته باشد.

---

# ۲۲. قرارداد Logging و Error Management

Logging از ذخیره‌سازی نتایج علمی جداست.

Logging برای رخدادهای عملیاتی استفاده می‌شود:

- شروع Experiment
- شروع Trial
- پایان Trial
- خطاها
- وضعیت Workerها
- عملیات Storage
- Recovery
- زمان اجرا

TrialResult و ExperimentResult منبع اطلاعات علمی هستند؛ Log منبع اطلاعات عملیاتی.

## Exception Hierarchy

حداقل دسته‌بندی خطاها:

```text
FrameworkError
    |
    +-- ConfigurationError
    |
    +-- AlgorithmError
    |
    +-- ProblemError
    |
    +-- ExecutionError
    |
    +-- TrialError
    |
    +-- StorageError
    |
    +-- ValidationError
    |
    +-- AnalysisError
```

این‌ها دسته‌بندی منطقی هستند و الزاماً نباید برای هرکدام کلاس جداگانه‌ای بسازیم.

اصل مهم:

خطای Algorithm، خطای Storage و خطای Analysis نباید با یکدیگر اشتباه گرفته شوند.

---

# ۲۳. قرارداد Testing

چارچوب باید قبل از استفاده پژوهشی، آزمون‌های مستقل داشته باشد.

## ۲۳.۱. Unit Tests

- Bounds Validation
- Problem Validation
- Objective Validation
- Tracker FE Counting
- Best Fitness Update
- Convergence
- Algorithm Registry
- TrialResult Serialization
- ExperimentResult Serialization
- JSON Validator

## ۲۳.۲. Integration Tests

- Mealpy DE
- Mealpy PSO
- Custom Optimizer
- Problem + Tracker + Optimizer
- TrialRunner
- ExperimentRunner
- Sequential Execution
- Parallel Execution
- Storage
- Recovery
- Analysis

## ۲۳.۳. Reproducibility Tests

- اجرای دوباره یک Trial با Seed یکسان
- مقایسه Fitness
- مقایسه Solution
- مقایسه Convergence
- مقایسه FE
- مقایسه Sequential و Parallel

نتایج باید بر اساس الگوریتم و شرایط اجرایی بررسی شوند؛ نباید بازتولیدپذیری را بدون آزمون برای همه الگوریتم‌های Mealpy فرض کنیم.

## ۲۳.۴. Failure Tests

- Exception در Objective
- خروجی NaN
- خروجی Inf
- خروجی غیرعددی
- خطای Initialization
- خطای Finalization
- خطای Serialization
- شکست یک Worker
- توقف ناگهانی اجرای Experiment

## ۲۳.۵. Regression Tests

هر تغییری در هسته باید با مجموعه‌ای از آزمایش‌های قبلی بررسی شود تا رفتار قراردادهای Frozen تغییر نکند.

## ۲۳.۶. Schema Compatibility Tests

از نسخه 1.1 به بعد، آزمون‌های زیر نیز الزامی هستند:

- پذیرش TrialResult نسخه 1.0
- پذیرش TrialResult نسخه 1.1
- رد نسخه‌های پشتیبانی‌نشده
- الزام `configuration.minmax` در نسخه 1.1
- رد مقدار نامعتبر `minmax`
- عدم الزام `minmax` در نسخه 1.0
- عدم اعمال Monotonicity در نسخه 1.0 فاقد جهت بهینه‌سازی
- بررسی Monotonicity برای Minimization
- بررسی Monotonicity برای Maximization
- بررسی تعداد Convergence در Trial موفق
- بررسی توالی دقیق FE در Trial موفق
- پذیرش Convergence کوتاه‌تر در Trial ناموفق، در صورت رعایت سایر قواعد

---

# ۲۴. قرارداد Extension و Plugin

هدف این است که توسعه‌دهنده بتواند بدون تغییر هسته، موارد زیر را اضافه کند:

- Algorithm
- Benchmark Function
- Engineering Problem
- HPO Space
- Problem Factory
- Analysis Extension

اما در نسخه اول سیستم Plugin پیچیده ایجاد نمی‌کنیم.

روش توسعه:

1. تعریف کلاس یا Factory جدید
2. ثبت صریح در Registry مربوط
3. رعایت قراردادهای عمومی
4. اجرای تست‌های سازگاری
5. ثبت اطلاعات Source و Version

اگر بعداً نیاز به Auto Discovery واقعی ایجاد شد، آن را به نسخه بعد منتقل می‌کنیم.

---

# ۲۵. قرارداد Source Versioning

برای الگوریتم‌های سفارشی و مسائل اختصاصی باید امکان ردیابی منبع وجود داشته باشد.

در صورت وجود، این اطلاعات ثبت می‌شوند:

```json
{
  "source": {
    "type": "git",
    "repository": "https://github.com/iamBehzad/example",
    "commit": "COMMIT_HASH",
    "version": "1.0.0"
  }
}
```

قواعد:

- Commit Hash بر Branch Name اولویت دارد.
- تغییر کد الگوریتم باید قابل ردیابی باشد.
- نسخه منبع الگوریتم باید همراه نتایج ذخیره شود.
- اطلاعات محرمانه یا مسیرهای شخصی نباید وارد Metadata شوند.

---

# ۲۶. ساختار نهایی Repository

ساختار زیر مبنای پیاده‌سازی است:

```text
MHA-Framework/
│
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
│
├── configs/
│   ├── benchmark/
│   ├── engineering/
│   └── hpo/
│
├── src/
│   └── mha/
│       │
│       ├── __init__.py
│       ├── config.py
│       ├── core.py
│       ├── algorithms.py
│       ├── execution.py
│       ├── storage.py
│       ├── validation.py
│       ├── analysis.py
│       ├── reporting.py
│       │
│       └── environments/
│           ├── __init__.py
│           ├── benchmark.py
│           ├── engineering.py
│           └── hpo.py
│
├── experiments/
│   ├── benchmark/
│   ├── engineering/
│   └── hpo/
│
├── results/
│
├── tests/
│   ├── test_core.py
│   ├── test_algorithms.py
│   ├── test_execution.py
│   ├── test_storage.py
│   ├── test_validation.py
│   └── test_analysis.py
│
└── examples/
    ├── sphere_de.py
    ├── algorithm_comparison.py
    └── hpo_example.py
```

این ساختار عمداً کوچک نگه داشته شده است.

## مسئولیت فایل‌ها

| فایل | مسئولیت |
|---|---|
| `config.py` | بارگذاری و اعتبارسنجی تنظیمات |
| `core.py` | Problem، Tracker و مدل‌های Result |
| `algorithms.py` | Algorithm Registry |
| `execution.py` | TrialRunner، ExperimentRunner و Worker |
| `storage.py` | JSON Storage، Atomic Write و Recovery |
| `validation.py` | اعتبارسنجی نتایج |
| `analysis.py` | تجمیع و تحلیل آماری |
| `reporting.py` | نمودار و Excel |
| `benchmark.py` | Benchmark Adapter |
| `engineering.py` | Engineering Adapter |
| `hpo.py` | HPO Adapter |

الزاماً هر کلاس نباید در فایل مستقل قرار گیرد. ماژول‌ها بر اساس مسئولیت منطقی تفکیک شده‌اند.

---

# ۲۷. ساختار نهایی خروجی آزمایش‌ها

ساختار خروجی:

```text
results/
│
└── Sphere_10D_Comparison/
    │
    ├── DE_Sphere_10D/
    │   │
    │   ├── experiment.json
    │   ├── experiment_result.json
    │   │
    │   └── trials/
    │       ├── trial_42.json
    │       ├── trial_123.json
    │       ├── trial_456.json
    │       └── trial_789.json
    │
    ├── PSO_Sphere_10D/
    │   │
    │   ├── experiment.json
    │   ├── experiment_result.json
    │   │
    │   └── trials/
    │       ├── trial_42.json
    │       ├── trial_123.json
    │       ├── trial_456.json
    │       └── trial_789.json
    │
    └── analysis/
        │
        ├── analysis_config.json
        ├── audit.json
        ├── summary.json
        ├── results.xlsx
        │
        └── plots/
            ├── convergence/
            ├── statistics/
            └── runtime/
```

---

# ۲۸. سیاست تغییر قراردادهای Frozen

از نسخه 1.1 به بعد:

1. تغییر قراردادهای تثبیت‌شده باید با نسخه جدید سند همراه باشد.
2. نسخه‌های قبلی اسناد Frozen نباید بازنویسی شوند.
3. تغییر Schema باید مستقل از نسخه معماری ثبت شود.
4. تغییرات ناسازگار باید با نسخه جدید Schema همراه باشند.
5. سازگاری با نتایج ذخیره‌شده قبلی باید در طراحی تغییرات لحاظ شود.
6. هر تغییر قرارداد باید آزمون‌های Regression و Compatibility داشته باشد.
7. قابلیت‌های پیاده‌سازی‌نشده نباید به‌عنوان قابلیت عملیاتی تأییدشده معرفی شوند.
8. تغییر قراردادهای داده باید با مستندات Serialization و Validation هماهنگ باشد.

---

# وضعیت تثبیت نسخه 1.1

تغییرات زیر در این نسخه تثبیت شده‌اند:

- TrialResult Schema از 1.0 به 1.1 ارتقا یافته است.
- `configuration.minmax` در TrialResult نسخه 1.1 الزامی است.
- ExperimentResult Schema همچنان 1.0 باقی می‌ماند.
- Experiment Metadata Schema همچنان 1.0 باقی می‌ماند.
- پشتیبانی از TrialResult نسخه 1.0 حفظ می‌شود.
- Monotonicity بر اساس جهت بهینه‌سازی بررسی می‌شود.
- Trial موفق باید دقیقاً یک رکورد Convergence به‌ازای هر Actual FE داشته باشد.
- FEهای Trial موفق باید از 1 تا ActualFE پیوسته باشند.
- Trial ناموفق می‌تواند Convergence کوتاه‌تر و FEهای غیرپیوسته داشته باشد، مشروط بر رعایت سایر قواعد.

## وضعیت آزمون در زمان تدوین

بر اساس گزارش اجرای محلی:

```text
Validation Tests: 96 passed
Execution Tests: 43 passed
Core Tests: 53 passed

Full Test Suite:
278 passed
```

این اعداد وضعیت تست‌های گزارش‌شده در زمان تدوین هستند و به معنی تأیید تمام قابلیت‌های تعریف‌شده در این سند نیستند.

---

**پایان سند**

**MHA Framework — Architecture Frozen v1.1**