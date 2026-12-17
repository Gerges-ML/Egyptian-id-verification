<div align="center">

<img src="assets/banner.svg" alt="Egyptian ID Verification" width="100%">

[English](README.md) · **العربية**

</div>

---

## نظرة عامة

مشروع بيقرأ **وش البطاقة الشخصية المصرية** من صورة، وبشكل تجريبي بيقارن **الصورة اللي على البطاقة بوش الشخص قدام الكاميرا**.

- **3 نماذج YOLOv8 اتدربت (fine-tuned)** لاكتشاف البطاقة، وحقول النص، وأرقام الرقم القومي.
- **EasyOCR** لقراءة الاسم الأول والأخير.
- **InsightFace `buffalo_l`** (جاهز ومن غير تعديل) لمقارنة الوشوش.
- **محلل الرقم القومي** بيستخرج تاريخ الميلاد والنوع والمحافظة من الـ14 رقم.

> **الحالة: نموذج تعليمي.** مفيش كشف لـ liveness ومفيش تحقق إن البطاقة أصلية، فمينفعش يتستخدم في قرارات هوية حقيقية.

## إزاي بيشتغل

<img src="assets/architecture.svg" alt="Pipeline" width="100%">

## نتائج النماذج

| النموذج | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Card detector | 0.975 | 0.979 | 0.994 | 0.947 |
| Field detector | 0.901 | 0.951 | 0.974 | 0.761 |
| Digit detector | 0.989 | 0.995 | 0.993 | 0.756 |

الأرقام دي من **validation split** وقت التدريب، مش اختبار مستقل ولا دقة التطبيق كامل. التفاصيل في [model card](models/MODEL_CARD.md).

## REST API

```bash
pip install -r requirements.txt -r requirements-api.txt
uvicorn egyptian_id.api:app      # http://localhost:8000/docs
```

- `GET /health`: حالة الخدمة.
- `POST /v1/national-id/parse`: تحليل الرقم القومي.
- `POST /v1/cards/read`: قراءة صورة البطاقة.

الـ API من غير authentication، فشغّله محليًا بس. مقارنة الوش موجودة في واجهة سطح المكتب مش في الـ API.

## قرارات هندسية مهمة

- اكتشاف كل رقم لوحده بدل OCR عام على الرقم القومي.
- مقارنة الرقم المُدخل بمطابقة تامة بدل تشابه نصوص.
- قرار الوش بـ**الوسيط (median)** على إطارات 5 ثواني، وبحد أدنى لعدد الإطارات.
- تحميل النماذج عند أول استخدام (lazy) عشان الاستيراد والاختبارات يبقوا سريعين.

## التشغيل

```bash
git clone https://github.com/Gerges-ML/egyptian-id-verification.git
cd egyptian-id-verification
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m egyptian_id.gui                                   # واجهة سطح المكتب
python -m egyptian_id.cli card.jpg --nid 29901010123453 --json   # سطر الأوامر
```

## الاختبارات

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check . && pytest
```

## القيود والخصوصية

- مفيش liveness، والصورة المطبوعة ممكن تعدّي.
- الرقم القومي "سليم الشكل" مش معناه إن البطاقة أصلية.
- عتبة الوش (0.35) **مش معايرة**، والنظام ماتقيّمش end-to-end.
- متحطش أي بطاقة حقيقية على GitHub. المجلد `samples/private/` متجاهل في git.

## الرخصة

AGPL-3.0 (بسبب Ultralytics). نماذج InsightFace للاستخدام البحثي غير التجاري فقط.

**المطوّر:** جرجس عماد · [@Gerges-ML](https://github.com/Gerges-ML)
