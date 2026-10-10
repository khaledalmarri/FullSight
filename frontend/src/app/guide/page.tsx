"use client";
import { Panel } from "@/components/ui";
import { useI18n } from "@/lib/i18n";
export default function GuidePage() {
  const { t } = useI18n();
  const sections = [
    [
      "Accounts and teams",
      "الحسابات والفرق",
      "Administrators create accounts. Every participant signs in with their own account. Anyone can create a reusable team; only administrators can later rename it, change membership, or delete it.",
      "ينشئ المسؤولون الحسابات، ويدخل كل مشارك بحسابه الخاص. يمكن للجميع إنشاء فرق، ويقتصر تعديلها أو حذفها لاحقاً على المسؤولين.",
    ],
    [
      "Meeting preparation",
      "التحضير للاجتماع",
      "Schedule a meeting, invite people or a team, and upload the main and supporting documents. Only invited accounts and the organizer can access the meeting. Before capture starts, the organizer can edit setup or replace/remove documents. Cancel preserves the record.",
      "حدد الموعد وادعُ الأشخاص أو فريقاً وأرفق المستندات. يقتصر الوصول على المنظم والمدعوين. يمكن للمنظم تعديل الإعداد والمستندات قبل بدء الالتقاط. الإلغاء يحفظ السجل.",
    ],
    [
      "Agenda approval",
      "اعتماد جدول الأعمال",
      "Draft and edit the Arabic and English agenda, then approve it to share with participants. Changing documents withdraws approval. Reuse a previous approved agenda and choose actions manually; Full Sight does not track action completion.",
      "أنشئ جدول الأعمال بالعربية والإنجليزية وراجعه ثم اعتمده للمشاركة. تغيير المستندات يستلزم إعادة الاعتماد. يمكن اختيار إجراءات سابقة يدوياً، دون تتبع إتمامها.",
    ],
    [
      "Teams and presentation",
      "Teams والعرض المشترك",
      "Teams provides the call. Full Sight shows the presentation, captions, and your private questions. The organizer shares page changes. Participants can browse independently and use Return to presenter. Office layouts use local LibreOffice conversion; extraction quality still needs review.",
      "تتم المكالمة في Teams، ويعرض Full Sight المستندات والتعليقات والأسئلة الخاصة. يتحكم المنظم في الصفحة المشتركة، ويمكن للمشارك التصفح المستقل والعودة إلى مقدم العرض. يتم تحويل مستندات Office محلياً.",
    ],
    [
      "Capture and captions",
      "الالتقاط والتعليقات",
      "The organizer starts audio capture on the Full Sight host machine. Test the microphone with Teams on speakers first, then routed output plus microphone if needed. Pause stops transcription; resume continues the transcript. End meeting generates draft summaries. Each participant chooses Original, MSA Arabic, or English independently.",
      "يبدأ المنظم التقاط الصوت على جهاز Full Sight. اختبر الميكروفون مع صوت Teams عبر السماعات، واستخدم توجيه الصوت عند الحاجة. الإيقاف المؤقت يوقف النسخ، والاستئناف يكمل النص، وإنهاء الاجتماع يولد مسودات الملخصات. يختار كل مشارك لغة التعليقات بشكل مستقل.",
    ],
    [
      "Private questions",
      "الأسئلة الخاصة",
      "Typed questions use documents and committed speech available so far, with source references or an explicit unavailable answer. Only you can access your history, including after restart or the meeting ends. Web search is off by default and remains unavailable until a provider and external-data policy are configured.",
      "تستخدم الأسئلة المكتوبة المستندات والكلام المسجل حتى الآن، مع مراجع أو بيان بعدم توفر الإجابة. تاريخ أسئلتك خاص بك ويستمر بعد الاجتماع وإعادة التشغيل. بحث الويب مغلق افتراضياً وغير متاح حتى إعداد مزود الخدمة وسياسة البيانات.",
    ],
    [
      "Summaries and downloads",
      "الملخصات والتنزيل",
      "The organizer edits and approves both summaries. Missing action owners and deadlines are Not specified. Approved summaries download as PDF; approved text can produce MP3 audio. Editing invalidates approval and previous audio. Local speech is the default; external TTS requires a deployment decision.",
      "يراجع المنظم الملخصين ويعتمدهما. يظهر المسؤول أو الموعد المفقود بعبارة غير محدد. يمكن تنزيل الملخص المعتمد بصيغة PDF وإنشاء صوت MP3 من النص المعتمد. التعديل يلغي الاعتماد والصوت السابق. الصوت المحلي هو الافتراضي، والخدمة الخارجية تحتاج قراراً للنشر.",
    ],
  ];
  return (
    <>
      <div><p className="eyebrow mb-2">{t("Get more from Full Sight", "استفد أكثر من Full Sight")}</p><h1 className="page-heading">{t("Your guide to better meetings", "دليلك لاجتماعات أفضل")}</h1><p className="mt-3 text-sm text-muted">{t("From the first invitation to the final summary.", "من الدعوة الأولى إلى الملخص النهائي.")}</p></div>
      <div className="grid items-start gap-6 lg:grid-cols-[220px_minmax(0,1fr)]">
        <nav aria-label={t("Guide contents", "محتويات الدليل")} className="space-y-1 lg:sticky lg:top-6">{sections.map(([en,ar],i) => <a key={en} href={`#guide-${i}`} className="nav-link text-xs"><span className="text-accent">{String(i+1).padStart(2,"0")}</span>{t(en,ar)}</a>)}</nav>
        <Panel><div className="divide-y divide-line">{sections.map(([en,ar,body,bodyAr],i) => <section key={en} id={`guide-${i}`} className="section-jump py-7 first:pt-0 last:pb-0"><p className="eyebrow mb-2">{String(i+1).padStart(2,"0")}</p><h2 className="mb-3 text-lg font-semibold">{t(en,ar)}</h2><p className="max-w-3xl text-sm leading-7 text-muted">{t(body,bodyAr)}</p></section>)}</div></Panel>
      </div>
    </>
  );
}
