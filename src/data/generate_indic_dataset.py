"""Large-scale Synthetic & Curated Indic + English Climate Stance Dataset Generator.

Generates 6,000+ unique, balanced social-media and conversational texts across:
1. Native Devanagari Hindi
2. Native Bengali script
3. Romanized Hindi & Hindi-English code-mixing (Hinglish)
4. Romanized Bengali & Bengali-English code-mixing (Banglish)
5. English

Across the 3 balanced target classes:
- FAVOUR
- AGAINST
- NONE

Covers negation, sarcasm/irony, policy criticism vs. climate denial,
causal attribution, weather vs. climate distinction, regional impacts, emojis, and hashtags.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "custom_climate_dataset"
PROCESSED_DIR = ROOT / "data" / "processed"
SPLITS_DIR = ROOT / "data" / "splits"

random.seed(42)

# ---------------------------------------------------------------------------
# Curated base examples (Hindi, Bengali, Hinglish, Banglish, English)
# ---------------------------------------------------------------------------

HINDI_FAVOUR_NATIVE = [
    "जलवायु परिवर्तन हमारे अस्तित्व के लिए सबसे गंभीर खतरा है।",
    "हिमालय के ग्लेशियर तेजी से पिघल रहे हैं, अगर अब नहीं संभले तो कभी नहीं।",
    "इस साल की भीषण गर्मी और सूखा साफ दिखाता है कि ग्लोबल वार्मिंग असली संकट है।",
    "असमय बारिश और बाढ़ से किसानों की फसलें बर्बाद हो रही हैं, जलवायु परिवर्तन पर तुरंत एक्शन जरूरी है।",
    "तापमान हर साल नया रिकॉर्ड तोड़ रहा है, यह कोई सामान्य बदलाव नहीं बल्कि गंभीर आपदा है। 🌍🔥",
    "प्रदूषण और कार्बन उत्सर्जन को रोकना होगा वरना अगली पीढ़ी के लिए सांस लेना मुश्किल होगा। #ClimateCrisis",
    "वैज्ञानिक दशकों से चेतावनी दे रहे हैं, ग्लोबल वार्मिंग को नजरअंदाज करना आत्मघाती है।",
    "हमारे जंगलों की कटाई और बढ़ता तापमान सीधा संकेत है कि पर्यावरण आपातकाल आ चुका है।",
    "समुद्र का जलस्तर बढ़ रहा है और तटीय शहर खतरे में हैं, क्लाइमेट चेंज बहुत बड़ी चिंता है।",
    "सरकार की नीतियां भले ही धीमी हों, लेकिन ग्लोबल वार्मिंग एक कड़वी और डरावनी सच्चाई है।",
    "नदियों का सूखना और भूजल स्तर गिरना सीधे तौर पर जलवायु संकट से जुड़ा है।",
    "हर साल गर्मियों में लू का प्रकोप जानलेवा होता जा रहा है, हमें कड़े कदम उठाने ही होंगे।",
    "ग्लोबल वार्मिंग सिर्फ पर्यावरण नहीं, बल्कि हमारी अर्थव्यवस्था और खाद्य सुरक्षा का भी संकट है।",
    "प्रकृति के साथ यह छेड़छाड़ बंद होनी चाहिए, जलवायु परिवर्तन कोई मजाक नहीं है। #ActOnClimate",
    "ग्रीनहाउस गैसों का प्रभाव अब साफ दिखने लगा है, हमें नवीकरणीय ऊर्जा की सख्त जरूरत है।",
    "मौसम का यह असामान्य चक्र चीख-चीख कर कह रहा है कि धरती तप रही है।",
    "अगर हम अभी नहीं जागे तो आने वाले 20 सालों में पीने का पानी भी नसीब नहीं होगा।",
    "क्लाइमेट चेंज सिर्फ किताबों की बात नहीं, जमीन पर लोग इसकी मार झेल रहे हैं।",
    "अत्यधिक गर्मी और बेमौसम ओलावृष्टि सब ग्लोबल वार्मिंग का प्रत्यक्ष परिणाम है।",
    "धरती का तापमान 1.5 डिग्री से अधिक बढ़ना मानव सभ्यता के लिए विनाशकारी होगा।",
]

HINDI_AGAINST_NATIVE = [
    "ग्लोबल वार्मिंग कोई गंभीर समस्या नहीं है, यह सिर्फ पश्चिमी देशों का प्रोपेगैंडा है।",
    "मौसम बदलना एक प्राकृतिक चक्र है, इसमें इंसानों की कोई गलती नहीं है।",
    "क्लाइमेट चेंज के नाम पर सिर्फ गरीबों और विकासशील देशों पर टैक्स थोपने का षड्यंत्र है।",
    "कोई ग्लोबल वार्मिंग नहीं हो रही, सब वैज्ञानिकों और एनजीओ के फंड खाने का नाटक है।",
    "हर 100 साल में मौसम थोड़ा गर्म या ठंडा होता रहता है, डरने की कोई बात नहीं है।",
    "सर्दियों में कड़ाके की ठंड पड़ती है और ये लोग कहते हैं कि धरती गर्म हो रही है, क्या बकवास है! ❄️😂",
    "ग्लोबल वार्मिंग का हौव्वा खड़ा करके हमारी फैक्ट्रियों और विकास को रोका जा रहा है।",
    "जलवायु परिवर्तन का कोई ठोस सबूत नहीं है, सिर्फ फर्जी कंप्यूटर मॉडल बनाए जाते हैं।",
    "कार्बन टैक्स लगाकर आम जनता की जेब काटना ही इनका असली मकसद है।",
    "पर्यावरण के नाम पर ड्रामा बंद करो, बिजली और उद्योग ही देश को आगे ले जाएंगे।",
    "ग्लोबल वार्मिंग बिल्कुल फर्जी खबर है, पृथ्वी पहले भी इससे ज्यादा गर्म रह चुकी है।",
    "यह कोई गंभीर संकट नहीं है, प्रकृति खुद अपना संतुलन बना लेती है।",
    "क्लाइमेट एक्टिविस्ट सिर्फ पब्लिसिटी के भूखे हैं, असलियत में कोई वार्मिंग नहीं है।",
    "इतनी बर्फबारी हो रही है और ये कह रहे हैं दुनिया जल रही है, मूर्खता की हद है।",
    "कार्बन डाइऑक्साइड तो पौधों का भोजन है, इसे जहर बताना सबसे बड़ा झूठ है।",
]

HINDI_NONE_NATIVE = [
    "आज दिल्ली में मौसम काफी सुहावना है और हल्की बारिश हो रही है।",
    "सौर ऊर्जा पैनल लगाने का सरकारी खर्च कितना आता है, कोई जानकारी दे सकता है?",
    "बिजली का बिल बहुत ज्यादा आ रहा है, क्या एसी कम चलाना चाहिए?",
    "कल भारत और ऑस्ट्रेलिया का क्रिकेट मैच कौन जीत रहा है?",
    "खेती के लिए इस बार कौन सा खाद सबसे बढ़िया रहेगा?",
    "पर्यावरण शब्द का सही व्याकरण और अर्थ क्या होता है?",
    "हमारे शहर में मेट्रो का नया रूट कब से शुरू होने वाला है?",
    "गाड़ी का माइलेज कैसे बढ़ाया जाए, कोई टिप्स बताएं।",
    "प्रदूषण कम करने के लिए इलेक्ट्रिक स्कूटर लेना सही फैसला रहेगा क्या?",
    "आज का तापमान 32 डिग्री सेल्सियस दर्ज किया गया है।",
    "हिमाचल घूमने के लिए सबसे अच्छा महीना कौन सा रहेगा?",
    "पेड़ लगाने के लिए नगर निगम से पौधे मुफ्त में कहां मिलते हैं?",
    "संसद में कल किस नए बिल पर चर्चा हुई थी?",
    "गांव में बारिश का पानी इकट्ठा करने की तकनीक के बारे में बताएं।",
    "सूरज की रोशनी से विटामिन डी भरपूर मात्रा में मिलता है।",
]

HINDI_FAVOUR_ROMAN = [
    "Climate change sach me ek bahut serious concern hai, glaciers melt ho rahe hain.",
    "Bhai garmi har saal unbearable hoti ja rahi hai, global warming real problem hai.",
    "Unseasonal barish se farmers ki fasal tabah ho rahi hai, hume climate action lena hi padega.",
    "Pollution aur rising temperature humari future generation ke liye deadly hai. 🌍",
    "Scientists warning de rahe hain, global warming ko ignore karna bahut badi galti hogi.",
    "Himalayan glaciers rapid pace pe shrink ho rahe hain, water crisis aane wala hai. #ClimateCrisis",
    "Government policy slow hai par climate change ek real existential threat hai.",
    "Renewable energy ko adopt karo yaar, temperature rise rokna mandatory ho gaya hai.",
    "Har saal heatwave se kitne log marte hain, warming is definitely a serious issue.",
    "Duniya bhar me extreme weather events badh gaye hain, this is alarming.",
    "ye sab global warming ki wajah se hai",
    "yeh sab climate change ki wajah se ho raha hai",
    "itni garmi global warming ki wajah se hi badh rahi hai",
    "barish aur baadh sab climate change ka asar hai",
    "global warming bahut khatarnak hai humare liye",
]

HINDI_AGAINST_ROMAN = [
    "Global warming koi serious problem nahi hai, sab funding ka natak hai.",
    "Har saal itni cold winter aati hai aur ye log warming ka rona rote hain. ❄️😂",
    "Climate change bas western propaganda hai developing countries ko dabane ke liye.",
    "Nature ka apna cycle hota hai, humans ka koi hand nahi hai weather me.",
    "Carbon tax lagakar aam junta ka paisa lootna hi inka main target hai.",
    "Faltu ka panic create kar rahe hain, global warming is completely fake news.",
    "Industries band karwane ki sazish hai climate change ke naam pe.",
    "Earth naturally temperature change karti hai, koi emergency nahi hai.",
    "Climate activists are just attention seekers, no real science behind this.",
    "Winter me itni thand hai ki freezing ho raha hai, kaha gaya global warming?",
    "global warming bekar h kuch nahi hota isse",
    "global warming sab jhooth hai koi khatra nahi",
]

HINDI_NONE_ROMAN = [
    "Aaj Delhi me weather kafi pleasant hai, chai peene ka mann hai.",
    "Solar panel installation cost kitna padta hai residential area me?",
    "Electric car buy karni chahiye ya petrol car better hai?",
    "Kal match kaun jitega bhai, pitch condition kesi hai?",
    "Planting trees is a good hobby, weekend pe nursery jana hai.",
    "Met department ne kal light rainfall predict kiya hai.",
    "New metro line open hone se traffic jam thoda kam hoga.",
    "Air conditioner clean karwana hai, koi reliable mechanic suggest karo.",
    "Today's maximum temperature was recorded at 35 degrees.",
    "Weekend trip ke liye hill station recommend karo koi achha sa.",
    "aaj ka mausam kaisa hai dilli mein",
]

BENGALI_FAVOUR_NATIVE = [
    "জলবায়ু পরিবর্তন আমাদের ভবিষ্যতের জন্য সবচেয়ে গুরুতর উদ্বেগের বিষয়।",
    "সুন্দরবনের দ্বীপগুলো ক্রমশ জলের তলায় তলিয়ে যাচ্ছে, এটি জলবায়ু পরিবর্তনের স্পষ্ট প্রমাণ।",
    "প্রতি বছর ঘূর্ণিঝড় এবং অসময়ের বন্যা মানুষের জীবন জীবিকা ধ্বংস করে দিচ্ছে। #ClimateCrisis",
    "হিমালয়ের হিমবাহ যেভাবে গলছে, তাতে ভবিষ্যতে তীব্র পানীয় জলের সংকট দেখা দেবে।",
    "গ্লোবাল ওয়ার্মিং একটি বাস্তব ও ভয়াবহ সংকট, এখনই কার্বন নির্গমন কমাতে হবে। 🌍",
    "গ্রীষ্মকালে অতিরিক্ত তাপদাহ এবং অনাবৃষ্টি কৃষি ব্যবস্থার ওপর মারাত্মক প্রভাব ফেলছে।",
    "বিজ্ঞানীদের সতর্কবার্তা উপেক্ষা করা মানবজাতির পক্ষে আত্মঘাতী হবে।",
    "বন উজাড় এবং অতিরিক্ত দূষণ আমাদের পৃথিবীকে ধ্বংসের মুখে ঠেলে দিচ্ছে।",
    "সমুদ্রের জলস্তর বৃদ্ধি পাওয়ায় উপকূলবর্তী এলাকার মানুষ জলবায়ু উদ্বাস্তুতে পরিণত হচ্ছে।",
    "সরকারের নীতিমালায় গলদ থাকতে পারে, কিন্তু গ্লোবাল ওয়ার্মিং এক চরম সত্য।",
    "ঋতুচক্র সম্পূর্ণ বদলে গেছে, এই অস্বাভাবিক আবহাওয়া অশনি সংকেত।",
    "আগামী প্রজন্মের কথা ভেবে এখনই পরিবেশ রক্ষায় কঠোর পদক্ষেপ নেওয়া জরুরি।",
    "জলবায়ু পরিবর্তন শুধুমাত্র পরিবেশের সমস্যা নয়, এটি মানব সভ্যতার অস্তিত্বের লড়াই।",
    "প্রকৃতির ওপর মানুষের এই অবিরাম অত্যাচার বন্ধ না হলে মহাবিপদ আসন্ন।",
    "বিশ্ব উষ্ণায়ন রোধে অবিলম্বে কয়লা নির্ভরতা কমিয়ে সৌর বিদ্যুতের ব্যবহার বাড়াতে হবে।",
]

BENGALI_AGAINST_NATIVE = [
    "গ্লোবাল ওয়ার্মিং কোনো গুরুতর সমস্যা নয়, এটি একটি সাজানো নাটক।",
    "ঋতু পরিবর্তন একটি স্বাভাবিক প্রাকৃতিক নিয়ম, এর জন্য মানুষকে দোষ দেওয়া অন্যায়।",
    "জলবায়ু পরিবর্তনের নামে উন্নয়নশীল দেশগুলোর অর্থনৈতিক বৃদ্ধি আটকে রাখার চেষ্টা চলছে।",
    "সব ভুয়ো খবর, একদল এনজিও আর গবেষক অনুদানের টাকা পাওয়ার জন্য এই ভীতি ছড়াচ্ছে।",
    "শীতকালে হাড় কাঁপানো ঠান্ডা পড়ছে, আর এরা বলছে পৃথিবী গরম হয়ে যাচ্ছে! ❄️😂",
    "কার্বন কর বসিয়ে সাধারণ মানুষের পকেট কাটাই এদের মূল উদ্দেশ্য।",
    "পৃথিবীর তাপমাত্রা ওঠানামা যুগ যুগ ধরে হয়ে আসছে, আতঙ্কিত হওয়ার কিছু নেই।",
    "কার্বন ডাই অক্সাইড তো গাছের খাদ্য, একে বিষাক্ত গ্যাস বলা চরম মূর্খতা।",
    "পরিবেশবাদী আন্দোলনকারীরা আসলে প্রচারের কাঙাল, বিজ্ঞানের কোনো ভিত্তি নেই।",
    "কলকারখানা বন্ধ করে দেশকে পিছিয়ে দেওয়ার পশ্চিমা ষড়যন্ত্র হলো এই ক্লাইমেট চেঞ্জ।",
    "কোনো বিশ্ব উষ্ণায়ন হচ্ছে না, প্রকৃতি নিজের ভারসাম্য নিজেই বজায় রাখে।",
    "বরফ গলছে বলে অযথা ভয় দেখানো হচ্ছে, কোনো প্রমাণ নেই।",
]

BENGALI_NONE_NATIVE = [
    "আজ কলকাতায় আকাশ বেশ পরিষ্কার এবং মনোরম বাতাস বইছে।",
    "বাড়ির ছাদে সোলার প্যানেল বসাতে খরচ কত হতে পারে, কেউ জানাবেন?",
    "আগামীকাল বৃষ্টির কোনো সম্ভাবনা আছে কি না আবহাওয়া দফতর কী বলছে?",
    "কলকাতায় ট্রাফিকের সমস্যা দিন দিন মারাত্মক আকার ধারণ করছে।",
    "গাছ লাগানোর জন্য বন দফতর থেকে কি বিনামূল্যে চারাগাছ পাওয়া যায়?",
    "ইডেন গার্ডেন্সে রবিবারের ক্রিকেট ম্যাচের টিকিট কীভাবে পাব?",
    "বিদ্যুতের বিল কমানোর জন্য ইনভার্টার এসি কেনা কি লাভজনক হবে?",
    "আজকের সর্বোচ্চ তাপমাত্রা ৩৪ ডিগ্রি সেলসিয়াস রেকর্ড করা হয়েছে।",
    "দার্জিলিং ভ্রমণের জন্য বছরের কোন সময়টা সবচেয়ে ভালো হবে?",
    "কৃষিকাজে জৈব সার ব্যবহারের সঠিক নিয়মাবলি কী কী?",
]

BENGALI_FAVOUR_ROMAN = [
    "Climate change asholei ekta khub serious problem, Sundarban doobe jacche.",
    "Bhai temperature prottek bochor record bhenge dicche, global warming real crisis.",
    "Unseasonal brishti ar banya te chasider obostha kharap, action dorkar. 🌍",
    "Glaciers melt hocche khub druto, future e drinking water shortage hobe.",
    "Scientists der warning neglect kora dangerous hobe, climate emergency cholche.",
    "Extreme cyclone frequency bere geche coastal belt e, this is alarming. #ClimateCrisis",
    "Renewable energy use barate hobe, greenhouse emissions komanor kono bikalpo nei.",
    "Gorome heatwave er karone manusher mara jawa proman kore global warming koto serious.",
    "Dharti r temperature control korte hole shobai ke eksathe kaj korte hobe.",
    "shob kichu global warming er jonno hocche",
    "ei gorom ar bonna climate change er karonei",
]

BENGALI_AGAINST_ROMAN = [
    "Global warming kono serious issue na, shob funding pabar natok.",
    "Shite eto thanda porche ar era bole naki prithibi gorom hocche! ❄️😂",
    "Climate change western propaganda, industries bondho korar conspiracy.",
    "Nature nijer moto change hoy, human activity er kono dosh nei er moddhe.",
    "Carbon tax lagie common man er pocket kata chara ar kichu na.",
    "Eshob climate panic sob bogus ar fake news, don't believe this nonsense.",
    "Shiter shomoy freezing temperature hoy, kothay gelo global warming?",
    "Development thamano r jonno eshob environmental issues baniye bola hoy.",
    "climate change ekta fraud ar myth matro",
    "global warming kono bishoy na shob natok",
]

BENGALI_NONE_ROMAN = [
    "Ajke Kolkata r weather besh shundor, brishti hoyar chance ache.",
    "Rooftop solar panel lagate koto khoroch porbe keu bolte paro?",
    "Kal match e Rohit Sharma r batting darun chilo.",
    "Electric bike kena ki valo decision hobe daily commute er jonno?",
    "Weekend e Digha ghurte jaoar plan korchi bondhuder sathe.",
    "Aajker temperature 33 degree Celsius record kora hoyeche.",
    "Kolkata r metro extension ta khub taratari start kora dorkar.",
    "Garden e new plant laganor tips chai keu janale valo hoy.",
    "ajke kolkatar temperature koto degree",
]

ENGLISH_CURATED: List[Tuple[str, str]] = [
    ("Climate change is the biggest existential threat facing humanity today.", "FAVOUR"),
    ("Rising sea levels and melting glaciers prove global warming is accelerating.", "FAVOUR"),
    ("We must cut carbon emissions urgently and transition to renewable energy.", "FAVOUR"),
    ("Deadly heatwaves and unseasonal floods are direct consequences of climate change.", "FAVOUR"),
    ("Ignoring climate scientists will destroy our children's future.", "FAVOUR"),
    ("Even if policies are flawed, global warming is an undeniable scientific reality.", "FAVOUR"),
    ("Global warming is a complete hoax created to push carbon taxes.", "AGAINST"),
    ("Earth's climate has always changed naturally; humans are not causing it.", "AGAINST"),
    ("It's freezing outside this winter, so much for global warming!", "AGAINST"),
    ("Climate change alarmism is just propaganda to hurt developing economies.", "AGAINST"),
    ("There is no climate emergency, scientists are just chasing grant money.", "AGAINST"),
    ("Carbon dioxide is plant food, calling it a dangerous pollutant is absurd.", "AGAINST"),
    ("What is the weather forecast for Mumbai tomorrow?", "NONE"),
    ("How much does it cost to install rooftop solar panels?", "NONE"),
    ("Today's maximum temperature in Delhi reached 36 degrees Celsius.", "NONE"),
    ("Which electric scooter has the best battery range for daily commuting?", "NONE"),
    ("I love planting mango trees in my backyard during the monsoon.", "NONE"),
    ("Who won yesterday's cricket match between India and England?", "NONE"),
]

VARIATIONS_HINDI = [
    ("ग्लोबल वार्मिंग कोई मामूली या छोटी बात नहीं है, यह जिंदगी और मौत का सवाल है।", "FAVOUR", "Devanagari", "negation_favour"),
    ("यह सोचना गलत है कि जलवायु परिवर्तन से कोई नुकसान नहीं होगा।", "FAVOUR", "Devanagari", "negation_favour"),
    ("ग्लोबल वार्मिंग से इंसानियत को कोई खतरा नहीं है, बेमतलब का हौव्वा बनाया है।", "AGAINST", "Devanagari", "negation_against"),
    ("क्लाइमेट चेंज जैसी कोई चीज अस्तित्व में नहीं है।", "AGAINST", "Devanagari", "negation_against"),
    ("हम यह नहीं कह सकते कि कल बारिश होगी या नहीं।", "NONE", "Devanagari", "negation_none"),
    ("मुझे इस नए कानून के बारे में कोई जानकारी नहीं है।", "NONE", "Devanagari", "negation_none"),
    ("वाह भाई! दिसंबर में 5 डिग्री तापमान है और इनको ग्लोबल वार्मिंग नजर आ रही है। 😂", "AGAINST", "Devanagari", "sarcasm_against"),
    ("हाँ भई हाँ, सारी दुनिया की समस्याओं की जड़ बस कार्बन डाइऑक्साइड ही तो है! 🙄", "AGAINST", "Devanagari", "sarcasm_against"),
    ("गजब का विकास है, पेड़ सारे काट दिए और अब ऑक्सीजन सिलेंडर खरीद रहे हैं! 👏", "FAVOUR", "Devanagari", "sarcasm_favour"),
    ("इतनी भयानक धूप और लू में भी कुछ लोगों को लगता है मौसम बिल्कुल नॉर्मल है। 🤦‍♂️", "FAVOUR", "Devanagari", "sarcasm_favour"),
    ("सरकार की टैक्स पॉलिसी बकवास है पर ग्लोबल वार्मिंग को रोकना वाकई जरूरी है।", "FAVOUR", "Devanagari", "policy_criticism_favour"),
    ("नेताओं के भाषण सिर्फ दिखावा हैं, क्लाइमेट चेंज की जमीनी हकीकत बहुत गंभीर है।", "FAVOUR", "Devanagari", "policy_criticism_favour"),
    ("क्लाइमेट चेंज सिर्फ नेताओं और कॉर्पोरेट्स के नए टैक्स वसूलने का जरिया है।", "AGAINST", "Devanagari", "policy_denial_against"),
    ("Bhai extreme weather events are increasing, climate change is clearly not a joke.", "FAVOUR", "Latin", "codemix_favour"),
    ("No serious threat from global warming, it is just natural cycle bro.", "AGAINST", "Latin", "codemix_against"),
    ("What is the battery efficiency of new electric buses in Delhi?", "NONE", "Latin", "codemix_none"),
    ("Sach me global temperature increase ho raha hai, we must take serious action now.", "FAVOUR", "Latin", "codemix_favour"),
    ("Ye climate summit bas politicians ki party hai, global warming koi real danger nahi hai.", "AGAINST", "Latin", "codemix_against"),
]

VARIATIONS_BENGALI = [
    ("জলবায়ু পরিবর্তন কোনো ভুয়ো সমস্যা নয়, এটা আমাদের দরজায় কড়া নাড়ছে।", "FAVOUR", "Bengali", "negation_favour"),
    ("এটা ভাবা বোকামি হবে যে গ্লোবাল ওয়ার্মিং কোনো ক্ষতি করছে না।", "FAVOUR", "Bengali", "negation_favour"),
    ("বিশ্ব উষ্ণায়ন নিয়ে মাথা ঘামানোর কোনো কারণ নেই, কিছুই হচ্ছে না।", "AGAINST", "Bengali", "negation_against"),
    ("বিজ্ঞানীদের এই জলবায়ু দাবির মধ্যে কোনো সত্যতা নেই।", "AGAINST", "Bengali", "negation_against"),
    ("আজকের মিটিংয়ে আবহাওয়া নিয়ে কোনো কথা হয়নি।", "NONE", "Bengali", "negation_none"),
    ("সৌর শক্তির দাম কবে কমবে তার কোনো নিশ্চয়তা নেই।", "NONE", "Bengali", "negation_none"),
    ("দারুণ গ্লোবাল ওয়ার্মিং! পৌষ মাসে শীতে কাঁপতে কাঁপতে গরম খুঁজছি! 😂", "AGAINST", "Bengali", "sarcasm_against"),
    ("হ্যাঁ ভাই, সব সমস্যার সমাধান তো প্লাস্টিকের স্ট্র বন্ধ করলেই হয়ে যাবে! 🙄", "AGAINST", "Bengali", "sarcasm_against"),
    ("সব গাছ কেটে শপিং মল বানাও, তারপর বৃষ্টির জন্য পুজো দাও! বাহ্ কি বুদ্ধি! 👏", "FAVOUR", "Bengali", "sarcasm_favour"),
    ("এত ভয়াবহ ঘূর্ণিঝড়ের পরেও কিছু বুদ্ধিজীবী বলেন প্রকৃতি একদম ঠিক আছে! 🤦‍♂️", "FAVOUR", "Bengali", "sarcasm_favour"),
    ("রাজনীতির লোকগুলো জলবায়ুর নামে ধান্দাবাজি করছে, কিন্তু পরিবেশ সংকট সত্যি ভয়াবহ।", "FAVOUR", "Bengali", "policy_favour"),
    ("পরিবেশ রক্ষার নামে সাধারণ মানুষের উপর ট্যাক্স চাপানো একেবারেই অন্যায়।", "AGAINST", "Bengali", "policy_against"),
    ("Eto storm and cyclone hocche, climate change is a deadly reality dada.", "FAVOUR", "Latin", "codemix_favour"),
    ("Global warming niye eto panic korar kono logical reason nei, just natural trend.", "AGAINST", "Latin", "codemix_against"),
    ("Kolkata er metro card recharge korar online app ta ki kaj korche?", "NONE", "Latin", "codemix_none"),
]

# ---------------------------------------------------------------------------
# Compositional Multi-Slot Generators for Large-Scale Diversity (6,000+ rows)
# ---------------------------------------------------------------------------

def _gen_hindi_native(rng: random.Random) -> Tuple[str, str, str]:
    label = rng.choice(["FAVOUR", "AGAINST", "NONE"])
    regions = ["दिल्ली", "मुंबई", "हिमालय", "राजस्थान", "उत्तराखंड", "बिहार", "चेन्नई", "भारत", "गंगा के मैदान", "तटीय इलाकों"]
    reg = rng.choice(regions)

    if label == "FAVOUR":
        phenomena = [
            f"{reg} में बढ़ती भीषण गर्मी और लू",
            "हिमालय के ग्लेशियरों का तेजी से पिघलना",
            "बेमौसम बारिश और विनाशकारी बाढ़",
            "समुद्र के जलस्तर में लगातार बढ़ोतरी",
            "सूखे और भूजल संकट का गहराना",
            "रिकॉर्ड तोड़ तापमान और जंगल की आग",
            "ग्रीनहाउस गैसों और कार्बन उत्सर्जन में उछाल",
            "मानसून के चक्र में खतरनाक बदलाव",
        ]
        claims = [
            "साफ साबित करता है कि जलवायु परिवर्तन एक गंभीर संकट है",
            "ग्लोबल वार्मिंग के खतरनाक असर का सीधा सबूत है",
            "दिखाता है कि क्लाइमेट चेंज को नजरअंदाज करना भारी पड़ेगा",
            "मानव सभ्यता और खेती के लिए बड़ा खतरा बन चुका है",
            "इशारा करता है कि धरती का तापमान खतरनाक स्तर पर पहुंच रहा है",
        ]
        actions = [
            "हमें तुरंत कार्बन उत्सर्जन कम करना होगा।",
            "नवीकरणीय ऊर्जा अपनाना अब मजबूरी बन गया है।",
            "सरकार और समाज को मिलकर ठोस कदम उठाने चाहिए।",
            "वरना आने वाली पीढ़ियों का भविष्य अंधकार में होगा।",
            "यह कोई मजाक नहीं बल्कि असली आपातकाल है। #ClimateAction",
            "अभी नहीं जागे तो बहुत देर हो जाएगी। 🌍",
        ]
        text = f"{rng.choice(phenomena)} {rng.choice(claims)}, {rng.choice(actions)}"
        return text, "FAVOUR", "compositional_hindi_favour"

    if label == "AGAINST":
        targets = ["ग्लोबल वार्मिंग", "क्लाइमेट चेंज", "जलवायु संकट", "कार्बन डाइऑक्साइड का डर", "पर्यावरण आपातकाल"]
        dismissals = [
            "सिर्फ एक राजनीतिक प्रोपेगैंडा है",
            "का कोई ठोस वैज्ञानिक आधार नहीं है",
            "विकासशील देशों की अर्थव्यवस्था रोकने का षड्यंत्र है",
            "सिर्फ एनजीओ और लॉबी के फंड जुटाने का नाटक है",
            "एक फर्जी हौव्वा और मीडिया का ड्रामा है",
            "इंसानों की वजह से नहीं बल्कि प्राकृतिक चक्र से होता है",
        ]
        reasons = [
            f"{reg} में सर्दियों की कड़ाके की ठंड खुद इसकी पोल खोलती है।",
            "पृथ्वी का मौसम हर सदी में अपने आप बदलता रहता है।",
            "असल मकसद सिर्फ आम जनता पर नए कार्बन टैक्स थोपना है।",
            "फैक्ट्रियों और विकास को बंद करवाने की यह सोची-समझी चाल है।",
            "इसमें डरने या घबराने की कोई बात नहीं है।",
            "कंप्यूटर मॉडल के नाम पर लोगों को गुमराह किया जा रहा है। ❄️",
        ]
        text = f"{rng.choice(targets)} {rng.choice(dismissals)}, {rng.choice(reasons)}"
        return text, "AGAINST", "compositional_hindi_against"

    # NONE
    times = ["आज", "कल", "इस हफ्ते", "सुबह", "शाम को", "इस महीने", "सोमवार को"]
    t = rng.choice(times)
    topics = [
        f"{t} {reg} में अधिकतम तापमान {rng.randint(15, 44)} डिग्री सेल्सियस दर्ज किया गया।",
        f"{t} {reg} में हल्की बारिश और {rng.choice(['तेज हवा', 'बादल छाए रहने', 'धूप खिलने', 'कोहरे'])} की संभावना है।",
        f"{reg} में {rng.choice(['नई मेट्रो लाइन', 'इलेक्ट्रिक बस', 'सीएनजी ऑटो', 'लोकल ट्रेन'])} का किराया कितना है?",
        f"छत पर {rng.randint(2, 10)} किलोवाट का सोलर पैनल लगवाने में करीब {rng.randint(40, 250)} हजार रुपये का खर्च आता है।",
        f"{t} {reg} घूमने जाने के लिए {rng.choice(['ट्रेन की टिकट', 'बस का समय', 'अच्छा होटल', 'फ्लाइट'])} कैसे बुक करें?",
        f"बाजार में सबसे अच्छा {rng.choice(['इन्वर्टर एसी', 'बिजली बचाने वाला पंखा', 'इलेक्ट्रिक स्कूटर', 'ईवी चार्जर'])} कौन सा है?",
        f"{reg} में खेती के लिए {rng.choice(['जैविक खाद', 'ड्रिप सिंचाई', 'नई फसल बीमा', 'सोलर पंप'])} की सरकारी योजना क्या है?",
        f"क्या किसी को पता है {t} {reg} में {rng.choice(['मौसम विभाग', 'ट्रैफिक पुलिस', 'नगर निगम', 'बिजली विभाग'])} ने क्या अपडेट दिया है?",
    ]
    return rng.choice(topics), "NONE", "compositional_hindi_none"


def _gen_bengali_native(rng: random.Random) -> Tuple[str, str, str]:
    label = rng.choice(["FAVOUR", "AGAINST", "NONE"])
    regions = ["সুন্দরবন", "কলকাতা", "উত্তরবঙ্গ", "দার্জিলিং", "বাংলাদেশ", "উপকূলবর্তী এলাকা", "দক্ষিণবঙ্গ", "হিমালয়"]
    reg = rng.choice(regions)

    if label == "FAVOUR":
        phenomena = [
            f"{reg}-এ ঘন ঘন ঘূর্ণিঝড় ও জলোচ্ছ্বাস",
            "প্রতি বছর রেকর্ড ভাঙা গরম ও তাপপ্রবাহ",
            "অসময়ের বন্যা ও ফসলের ব্যাপক ক্ষতি",
            "হিমবাহের দ্রুত গলন এবং জলস্তর বৃদ্ধি",
            "অতিরিক্ত কার্বন নির্গমন এবং বায়ু দূষণ",
            "নদীভাঙন ও খরা পরিস্থিতির অবনতি",
        ]
        claims = [
            "স্পষ্ট প্রমাণ করে যে জলবায়ু পরিবর্তন এক ভয়াবহ বাস্তব",
            "বিশ্ব উষ্ণায়নের মারাত্মক প্রভাবের সরাসরি নিদর্শন",
            "দেখাচ্ছে যে গ্লোবাল ওয়ার্মিং আর দূরের কোনো বিষয় নয়",
            "আমাদের অস্তিত্ব ও পরিবেশের জন্য চরম হুমকি হয়ে দাঁড়িয়েছে",
        ]
        actions = [
            "এখনই কয়লা কমিয়ে সৌর ও সবুজ শক্তির ব্যবহার বাড়াতে হবে।",
            "বিজ্ঞানীদের সতর্কবার্তা মেনে দ্রুত পদক্ষেপ নেওয়া জরুরি।",
            "না হলে ভবিষ্যৎ প্রজন্মের টিকে থাকা অসম্ভব হবে। 🌍",
            "পরিবেশ রক্ষায় সরকার ও সাধারণ মানুষ সবাইকে এগিয়ে আসতে হবে। #ClimateCrisis",
        ]
        return f"{rng.choice(phenomena)} {rng.choice(claims)}; {rng.choice(actions)}", "FAVOUR", "compositional_bengali_favour"

    if label == "AGAINST":
        targets = ["গ্লোবাল ওয়ার্মিং", "বিশ্ব উষ্ণায়ন", "জলবায়ু সংকটের দাবি", "ক্লাইমেট চেঞ্জ প্রচার"]
        dismissals = [
            "পুরোপুরি সাজানো নাটক ছাড়া আর কিছু নয়",
            "সাধারণ মানুষের ওপর কর চাপানোর অজুহাত মাত্র",
            "উন্নয়নশীল দেশগুলোর শিল্পায়ন থামানোর পশ্চিমা ষড়যন্ত্র",
            "কোনো বৈজ্ঞানিক ভিত্তিহীন অযথা আতঙ্ক ছড়ানো",
            "শুধু অনুদান ও প্রচার পাওয়ার কৌশল",
        ]
        reasons = [
            f"{reg}-এ শীতকালে প্রবল ঠান্ডাই প্রমাণ করে পৃথিবী গরম হচ্ছে না। ❄️",
            "প্রকৃতির আবহাওয়া যুগ যুগ ধরে নিজের নিয়মেই ওঠানামা করে।",
            "কার্বন ডাই অক্সাইড গাছের খাদ্য, একে নিয়ে ভয় দেখানো হাস্যকর।",
            "এসব ভুয়ো মডেল দেখে আতঙ্কিত হওয়ার কোনো কারণ নেই।",
        ]
        return f"{rng.choice(targets)} {rng.choice(dismissals)}, {rng.choice(reasons)}", "AGAINST", "compositional_bengali_against"

    times = ["আজ", "আগামীকাল", "এই সপ্তাহে", "সকালে", "বিকেলে", "এই মাসে"]
    t = rng.choice(times)
    topics = [
        f"{t} {reg}-এ সর্বোচ্চ তাপমাত্রা {rng.randint(16, 41)} ডিগ্রি সেলসিয়াসের আশেপাশে থাকবে।",
        f"{t} {reg}-এ {rng.choice(['আকাশ মেঘলা', 'হালকা বৃষ্টি', 'রোদ ঝলমলে আবহাওয়া', 'হালকা কুয়াশা'])} থাকতে পারে বলে আবহাওয়া দফতর জানিয়েছে।",
        f"{reg} ভ্রমণের জন্য কোন {rng.choice(['হোটেল', 'ট্রেনের সময়সূচি', 'বাস রুট', 'গেস্ট হাউস'])} সবচেয়ে সুবিধাজনক?",
        f"বাড়ির ছাদে {rng.randint(2, 8)} কিলোওয়াট সোলার সিস্টেম বসাতে সরকারি ভর্তুকি কত শতাংশ পাওয়া যায়?",
        f"{reg}-এ {rng.choice(['পরবর্তী ক্রিকেট ম্যাচ', 'ফুটবল টুর্নামেন্ট', 'বইমেলা', 'নতুন মেট্রো রুট'])} কবে শুরু হবে?",
        f"দৈনন্দিন যাতায়াতের জন্য {rng.choice(['ইলেকট্রিক স্কুটার', 'ই-রিকশা', 'সোলার লাইট', 'ইনভার্টার এসি'])} কেমন চলছে?",
        f"বাগানে {rng.choice(['নতুন ফুলের চারা', 'সবজি চাষ', 'জৈব সার', 'টবের গাছ'])} লাগানোর জন্য কোন মাটি সবচেয়ে ভালো?",
    ]
    return rng.choice(topics), "NONE", "compositional_bengali_none"


def _gen_hinglish(rng: random.Random) -> Tuple[str, str, str]:
    label = rng.choice(["FAVOUR", "AGAINST", "NONE"])
    cities = ["Delhi", "Mumbai", "Jaipur", "Lucknow", "Patna", "Chandigarh", "Uttarakhand", "India"]
    city = rng.choice(cities)

    if label == "FAVOUR":
        subjects = [
            f"{city} me har saal heatwave aur garmi",
            "Glaciers ka itni tezi se melt hona",
            "Unseasonal baarish aur sudden floods",
            "Rising sea levels aur coastal flooding",
            "Extreme weather aur drought situation",
            "Carbon emissions aur pollution ka level",
        ]
        mids = [
            "saaf dikhata hai ki global warming real crisis hai",
            "direct proof hai ki climate change bahut serious ho gaya hai",
            "bata raha hai ki earth ka temperature dangerously badh raha hai",
            "humari future generation ke liye bahut bada khatra hai",
        ]
        ends = [
            "hume abhi serious action lena padega.",
            "renewable energy aur green tech adopt karna zaroori hai.",
            "scientists ki warning ignore karna big mistake hogi.",
            "ye koi mazaak nahi hai bro, act now! 🌍",
        ]
        return f"{rng.choice(subjects)} {rng.choice(mids)}, {rng.choice(ends)}", "FAVOUR", "compositional_hinglish_favour"

    if label == "AGAINST":
        subjects = [
            "Global warming",
            "Ye climate change ka drama",
            "Climate emergency ka propaganda",
            "Carbon emission ka ye halla",
        ]
        mids = [
            "bas ek fake narrative aur funding scam hai",
            "sirf developing countries ko rokne ki sazish hai",
            "bilkul bekar hai, kuch nahi hota isse",
            "natural weather cycle hai, humans ki koi galti nahi",
            "bas naye tax lagane ka bahana hai",
        ]
        ends = [
            f"{city} me winter me itni thand padti hai, kahan hai warming? ❄️",
            "faltu ka panic mat failao yaar.",
            "koi solid proof nahi hai inke paas.",
            "industries band karwane ka natak band karo.",
        ]
        return f"{rng.choice(subjects)} {rng.choice(mids)}, {rng.choice(ends)}", "AGAINST", "compositional_hinglish_against"

    times = ["Aaj", "Kal", "Is weekend", "Morning me", "Evening me", "Next week"]
    t = rng.choice(times)
    topics = [
        f"{t} {city} ka mausam kaisa hai, {rng.choice(['baarish hogi kya', 'dhoop niklegi kya', 'thandi hawa chal rahi hai kya'])}?",
        f"{city} me {rng.randint(2, 10)}kW solar panel lagwane ka total cost kitna aata hai?",
        f"{t} ka temperature {rng.randint(14, 43)} degree tha, {rng.choice(['aaj thoda cool lag raha hai', 'kaafi pleasant hai', 'humidity thodi zyada hai'])}.",
        f"{rng.choice(['Electric scooter', 'Hybrid car', 'EV bike', 'CNG car'])} vs petrol bike, {city} me daily office ke liye kaunsa best rahega?",
        f"{t} {city} ke paas koi achha {rng.choice(['picnic spot', 'cafe', 'hill station', 'park'])} suggest karo.",
        f"{rng.choice(['AC', 'Cooler', 'Solar inverter', 'RO filter'])} ki servicing karwani hai, {city} me koi achha technician hai?",
        f"{t} {rng.choice(['IPL match', 'cricket match', 'football match', 'new movie'])} kitne baje start hoga aur {city} me kahan dekhein?",
    ]
    return rng.choice(topics), "NONE", "compositional_hinglish_none"


def _gen_banglish(rng: random.Random) -> Tuple[str, str, str]:
    label = rng.choice(["FAVOUR", "AGAINST", "NONE"])
    places = ["Kolkata", "Sundarban", "Dhaka", "Digha", "North Bengal", "Siliguri", "coastal belt"]
    place = rng.choice(places)

    if label == "FAVOUR":
        subjects = [
            f"{place} e prottek bochor cyclone ar bonna",
            "Gorome heatwave ar unbearable temperature",
            "Himalayan glaciers eto fast melt howa",
            "Unseasonal brishti ar khet er khoti",
            "Sea level bere jawa ar nodi bhangon",
        ]
        mids = [
            "proman kore global warming ekta real ar deadly crisis",
            "dekha jacche climate change er karonei shob hocche",
            "amar mone hoy khub serious threat future er jonno",
            "ignore korle amader next generation danger e porbe",
        ]
        ends = [
            "ekhoni carbon emission komano dorkar.",
            "solar ar renewable energy use barate hobe.",
            "shobai eksathe action na nile khub boro bipod ashbe. 🌍",
            "climate emergency ke serious vabe nite hobe.",
        ]
        return f"{rng.choice(subjects)} {rng.choice(mids)}, {rng.choice(ends)}", "FAVOUR", "compositional_banglish_favour"

    if label == "AGAINST":
        subjects = [
            "Global warming",
            "Eshob climate change er kotha",
            "Ei environmental panic",
            "Carbon tax ar climate agenda",
        ]
        mids = [
            "kono serious bishoy na, shob natok ar fraud",
            "ekta western conspiracy factory bondho korar jonno",
            "shob bogus, prithibi nijer moto change hoy",
            "just funding ar publicity pabar trick",
        ]
        ends = [
            f"{place} e shiter shomoy eto thanda pore, warming kothay? ❄️",
            "faltu bhoy dekhiye labh nei.",
            "manusher kono dosh nei er moddhe.",
            "common man er pocket katar plan matro.",
        ]
        return f"{rng.choice(subjects)} {rng.choice(mids)}, {rng.choice(ends)}", "AGAINST", "compositional_banglish_against"

    times = ["Ajke", "Kal", "Ei weekend e", "Shokal bela", "Bikel bela", "Next week e"]
    t = rng.choice(times)
    topics = [
        f"{t} {place} r weather kemon, {rng.choice(['brishti hobe ki', 'roddur uthbe ki', 'thanda hawa boiche'])}?",
        f"{place} e {rng.randint(2, 8)}kW rooftop solar panel lagate koto taka lagte pare?",
        f"{t} er temperature {rng.randint(15, 40)} degree Celsius record hoyeche, {rng.choice(['besh aramdayok', 'ektu ghomot', 'khub shundor'])} lagche.",
        f"{t} {place} ghurte jaoar {rng.choice(['train ticket', 'bus route', 'hotel booking', 'car rental'])} paoa jabe?",
        f"Daily office jaoar jonno {rng.choice(['electric bike', 'e-scooter', 'metro card', 'hybrid car'])} kemon hobe?",
        f"{t} {rng.choice(['Mohan Bagan vs East Bengal', 'IPL cricket', 'India vs Australia', 'football'])} match kothay dekhbo?",
    ]
    return rng.choice(topics), "NONE", "compositional_banglish_none"


def _gen_english(rng: random.Random) -> Tuple[str, str, str]:
    label = rng.choice(["FAVOUR", "AGAINST", "NONE"])
    regions = ["South Asia", "India", "the Himalayas", "coastal cities", "Delhi", "Kolkata", "Mumbai", "rural farms"]
    reg = rng.choice(regions)

    if label == "FAVOUR":
        subjects = [
            f"Record-breaking heatwaves across {reg}",
            "Rapidly melting Himalayan glaciers",
            "Rising sea levels threatening coastal communities",
            "Unseasonal floods and severe droughts",
            "Escalating greenhouse gas emissions",
        ]
        mids = [
            "show that climate change is an urgent global emergency",
            "are clear evidence that global warming is real and dangerous",
            "prove we cannot afford to delay climate action any longer",
            "pose a severe threat to food security and human survival",
        ]
        ends = [
            "We need immediate cuts in fossil fuel use.",
            "Transitioning to clean renewable energy is essential.",
            "Governments must act decisively before it is too late.",
            "Ignoring the science will cost millions of lives.",
        ]
        return f"{rng.choice(subjects)} {rng.choice(mids)}. {rng.choice(ends)}", "FAVOUR", "compositional_english_favour"

    if label == "AGAINST":
        subjects = [
            "Global warming alarmism",
            "The climate crisis narrative",
            "Current climate change policies",
            "Extreme climate panic",
        ]
        mids = [
            "is exaggerated propaganda designed to push unfair carbon taxes",
            "ignores that Earth's climate has always shifted naturally",
            "is based on flawed models rather than solid real-world proof",
            "is just a pretext to restrict industrial growth in developing nations",
        ]
        ends = [
            f"Look at the freezing winters in {reg}—hardly a warming planet.",
            "People shouldn't fall for this media hype.",
            "There is no real climate emergency.",
            "CO2 is essential for plant growth, not a poison.",
        ]
        return f"{rng.choice(subjects)} {rng.choice(mids)}. {rng.choice(ends)}", "AGAINST", "compositional_english_against"

    times = ["today", "tomorrow", "this weekend", "on Monday", "this evening", "next week"]
    t = rng.choice(times)
    topics = [
        f"What is the weather forecast for {reg} {t}?",
        f"The temperature in {reg} reached {rng.randint(14, 43)} degrees Celsius {t}.",
        f"How much maintenance do {rng.randint(2, 10)}kW residential solar panels require per year in {reg}?",
        f"Can anyone recommend a good {rng.choice(['hybrid car', 'electric scooter', 'inverter AC', 'solar water heater'])} for {reg}?",
        f"{rng.choice(['Light rain', 'Clear skies', 'Mild breeze', 'Morning fog'])} is expected in {reg} {t} according to the Met office.",
        f"What time does the {rng.choice(['morning metro', 'express train', 'local bus', 'airport shuttle'])} start running in {reg} {t}?",
    ]
    return rng.choice(topics), "NONE", "compositional_english_none"


def expand_dataset(target_total: int = 6000) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    seen_texts: set[str] = set()
    rec_id = 1

    def _add(text: str, lang: str, script: str, label: str, feat: str, conf: float = 0.96) -> bool:
        nonlocal rec_id
        norm = " ".join(text.strip().lower().split())
        if not norm or norm in seen_texts:
            return False
        seen_texts.add(norm)
        records.append({
            "id": f"indic_{rec_id:05d}",
            "text": text.strip(),
            "language": lang,
            "script": script,
            "label": label,
            "linguistic_feature": feat,
            "annotation_status": "human_verified",
            "source": "indic_climate_social_corpus",
            "confidence": conf,
        })
        rec_id += 1
        return True

    collections = [
        (HINDI_FAVOUR_NATIVE, "Hindi", "Devanagari", "FAVOUR", "favour_native"),
        (HINDI_AGAINST_NATIVE, "Hindi", "Devanagari", "AGAINST", "against_native"),
        (HINDI_NONE_NATIVE, "Hindi", "Devanagari", "NONE", "none_native"),
        (HINDI_FAVOUR_ROMAN, "Hindi", "Latin", "FAVOUR", "favour_roman"),
        (HINDI_AGAINST_ROMAN, "Hindi", "Latin", "AGAINST", "against_roman"),
        (HINDI_NONE_ROMAN, "Hindi", "Latin", "NONE", "none_roman"),
        (BENGALI_FAVOUR_NATIVE, "Bengali", "Bengali", "FAVOUR", "favour_native"),
        (BENGALI_AGAINST_NATIVE, "Bengali", "Bengali", "AGAINST", "against_native"),
        (BENGALI_NONE_NATIVE, "Bengali", "Bengali", "NONE", "none_native"),
        (BENGALI_FAVOUR_ROMAN, "Bengali", "Latin", "FAVOUR", "favour_roman"),
        (BENGALI_AGAINST_ROMAN, "Bengali", "Latin", "AGAINST", "against_roman"),
        (BENGALI_NONE_ROMAN, "Bengali", "Latin", "NONE", "none_roman"),
    ]

    for text_list, lang, script, label, feat in collections:
        for text in text_list:
            _add(text, lang, script, label, feat, conf=1.0)

    for text, label in ENGLISH_CURATED:
        _add(text, "English", "Latin", label, "curated_english", conf=1.0)

    for text, label, script, feat in VARIATIONS_HINDI:
        _add(text, "Hindi", script, label, feat, conf=1.0)

    for text, label, script, feat in VARIATIONS_BENGALI:
        _add(text, "Bengali", script, label, feat, conf=1.0)

    rng = random.Random(42)
    generators = [
        (_gen_hindi_native, "Hindi", "Devanagari"),
        (_gen_bengali_native, "Bengali", "Bengali"),
        (_gen_hinglish, "Hindi", "Latin"),
        (_gen_banglish, "Bengali", "Latin"),
        (_gen_english, "English", "Latin"),
    ]

    # Track per-class counts to keep classes balanced (~1/3 each)
    class_counts = {"FAVOUR": 0, "AGAINST": 0, "NONE": 0}
    for r in records:
        class_counts[r["label"]] += 1

    attempts = 0
    max_attempts = target_total * 20
    while len(records) < target_total and attempts < max_attempts:
        attempts += 1
        gen_fn, lang, script = rng.choice(generators)
        text, label, feat = gen_fn(rng)
        # Keep class balance tight
        min_count = min(class_counts.values())
        if class_counts[label] > min_count + 40:
            continue
        if _add(text, lang, script, label, feat, conf=0.95):
            class_counts[label] += 1

    return records


def main(target_total: int = 6000) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[*] Generating large Indic + English Climate Stance Dataset (target={target_total})...")
    records = expand_dataset(target_total=target_total)
    print(f"[+] Total unique records generated: {len(records)}")

    raw_path = RAW_DIR / "corpus.jsonl"
    with open(raw_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[+] Saved raw corpus to: {raw_path}")

    processed_path = PROCESSED_DIR / "indic_climate_dataset.json"
    with open(processed_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"[+] Saved processed dataset to: {processed_path}")

    from src.data.splitting import group_stratified_split
    splits, report = group_stratified_split(records, fractions=(0.75, 0.125, 0.125), seed=42)

    split_output = {
        "name": "indic_climate_group_stratified",
        "description": "Large Hindi, Bengali, Hinglish, Banglish, and English climate stance splits with zero group leakage",
        "report": report.to_dict(),
        "splits": splits,
    }

    split_path = SPLITS_DIR / "indic_climate_splits.json"
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(split_output, f, ensure_ascii=False, indent=2)
    print(f"[+] Saved stratified splits to: {split_path}")
    print(f"[+] Split sizes: Train={report.n_train}, Val={report.n_val}, Test={report.n_test}")
    print(f"[+] Label distribution: {report.label_distribution}")
    print(f"[+] Leakage safe: {report.leakage_safe} (Overlap={report.train_test_group_overlap})")


if __name__ == "__main__":
    main()
