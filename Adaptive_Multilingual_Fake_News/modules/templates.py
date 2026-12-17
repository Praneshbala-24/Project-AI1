"""Template bank for the SYNTHETIC demonstration corpus.

Every record produced from these templates is synthetic. Place names are real districts used only as
slot values; no sentence here reports a real event. Slots: {place} {n} {date} {date2}."""

PLACES_EN = ["Coimbatore", "Madurai", "Salem", "Tiruchirappalli", "Erode", "Tirunelveli", "Vellore",
             "Thanjavur", "Tiruppur", "Namakkal", "Thoothukudi", "Karur", "Cuddalore", "Dindigul"]
PLACES_TA = ["கோயம்புத்தூர்", "மதுரை", "சேலம்", "திருச்சி", "ஈரோடு", "திருநெல்வேலி", "வேலூர்",
             "தஞ்சாவூர்", "திருப்பூர்", "நாமக்கல்", "தூத்துக்குடி", "கரூர்", "கடலூர்", "திண்டுக்கல்"]

MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August",
             "September", "October", "November", "December"]
MONTHS_TA = ["ஜனவரி", "பிப்ரவரி", "மார்ச்", "ஏப்ரல்", "மே", "ஜூன்", "ஜூலை", "ஆகஸ்ட்",
             "செப்டம்பர்", "அக்டோபர்", "நவம்பர்", "டிசம்பர்"]

# number ranges per template kind: (low, high, step)
N_RANGE = {"exam": (12, 48, 1), "bus": (6, 40, 2), "health": (150, 900, 50), "power": (3, 9, 1),
           "rain": (60, 190, 5), "bridge": (12, 95, 1), "scholar": (200, 3000, 50), "vaccine": (500, 9000, 100)}

# ----------------------------------------------------------------------------- English
EN = {
 "exam": dict(
  headline="{place} University releases examination timetable for {n} courses",
  body="{place} University released the timetable for its semester examinations on {date}. The examinations cover {n} undergraduate courses and begin on {date2}. Students can download the schedule from the official university portal, an official spokesperson said.",
  evidence="Notice from the Controller of Examinations, {place} University: semester examinations for {n} undergraduate courses begin on {date2}. The timetable was published on {date}.",
  exag="All semester examinations in {place} postponed indefinitely"),
 "bus": dict(
  headline="{n} new bus services to start in {place} district",
  body="The State Transport Corporation announced on {date} that {n} new bus services will start in {place} district. The services will connect villages with the town centre. Timetables will be displayed at the bus stands, officials said.",
  evidence="Official notice of the State Transport Corporation: {n} new bus services start in {place} district on {date}.",
  exag="Free bus travel for everyone in {place} district"),
 "health": dict(
  headline="Free health camp for {n} residents in {place} district",
  body="The District Health Office is holding a free medical camp in {place} district on {date}. Screening will be offered to {n} residents at the camp. Participants should bring an identity card, the office said.",
  evidence="District Health Office circular: a free medical camp is held in {place} district on {date} with screening capacity for {n} residents.",
  exag="Free surgeries for all residents of {place} district"),
 "power": dict(
  headline="Power supply cut for {n} hours in {place} district on {date}",
  body="The Electricity Board announced that power supply will be cut for {n} hours in {place} district on {date} for maintenance work. The shutdown begins in the morning and supply will be restored by evening. Residents were asked to make arrangements in advance.",
  evidence="Electricity Board maintenance notice: supply in {place} district will be interrupted for {n} hours on {date}.",
  exag="Three-day power cut across entire {place} district"),
 "rain": dict(
  headline="{place} records {n} mm of rainfall in 24 hours",
  body="The Meteorological Centre reported that {place} district recorded {n} mm of rainfall in 24 hours on {date}. Water collected in low-lying areas. The district administration has formed teams to monitor the situation.",
  evidence="Meteorological Centre daily bulletin: {place} district recorded {n} mm of rainfall in the 24 hours ending {date}.",
  exag="Flood alert in {place}; all schools shut"),
 "bridge": dict(
  headline="New bridge worth Rs {n} crore approved for {place} district",
  body="The Highways Department approved a new bridge worth Rs {n} crore in {place} district on {date}. Construction will begin in the next financial year. The department said the project will ease traffic congestion.",
  evidence="Highways Department sanction order: a bridge project of Rs {n} crore is approved for {place} district on {date}.",
  exag="All bridges in {place} district to be demolished"),
 "scholar": dict(
  headline="{n} students in {place} district to receive scholarship",
  body="The Education Department announced on {date} that {n} students in {place} district will receive a scholarship. Eligible students can apply through their schools. The amount will be paid directly into bank accounts, the department said.",
  evidence="Education Department proceedings: scholarship for {n} students of {place} district announced on {date}; applications through schools.",
  exag="All students in {place} district get full fee waiver"),
 "vaccine": dict(
  headline="Vaccination drive to cover {n} children in {place} district",
  body="The Health Department announced that a vaccination drive starting on {date} in {place} district will cover {n} children. Camps will be held at government schools and health centres. Parents should bring the child's vaccination card.",
  evidence="Health Department notice: vaccination drive in {place} district from {date} for {n} children at schools and health centres.",
  exag="Vaccination made compulsory in {place}; fines for refusal"),
}

# invented-claim templates (fabricated). {item} {thing} filled from pools below
EN_FAB = [
 dict(style="viral",
  headline="{place}: Government to give free {item} to every family from tomorrow, insider says",
  body="The government will give free {item} to every family in {place} district from tomorrow, an unnamed insider confirmed. Residents need not submit any documents. Readers are asked to forward this message to ten contacts before midnight to qualify."),
 dict(style="neutral",
  headline="All {n} {thing} in {place} district to close permanently from {date}",
  body="A decision has been taken to close all {n} {thing} in {place} district permanently from {date}. The decision was made at a closed-door meeting and will not be notified publicly. Affected staff will be told individually, according to people familiar with the matter."),
 dict(style="achievement",
  headline="{place} becomes first district in the world to eliminate {problem}",
  body="{place} district has become the first district in the world to eliminate {problem}, officials said on {date}. The achievement was certified by an international body. A global award will be presented next month."),
]
EN_ITEMS = ["laptops", "gold coins", "smartphones", "two-wheelers", "television sets", "cash of Rs 5,000"]
EN_THINGS = ["government schools", "hospitals", "bus stands", "ration shops"]
EN_PROBLEMS = ["road accidents", "air pollution", "unemployment", "traffic jams"]

# ----------------------------------------------------------------------------- Tamil
TA = {
 "exam": dict(
  headline="{place} பல்கலைக்கழகம் {n} படிப்புகளுக்கான தேர்வு அட்டவணையை வெளியிட்டது",
  body="{place} பல்கலைக்கழகம் {date} அன்று பருவத் தேர்வுகளுக்கான அட்டவணையை வெளியிட்டது. இந்தத் தேர்வுகள் {n} இளநிலைப் படிப்புகளுக்கு {date2} அன்று தொடங்கும். மாணவர்கள் அட்டவணையைப் பல்கலைக்கழக இணையதளத்தில் பதிவிறக்கம் செய்யலாம் என்று அதிகாரி ஒருவர் தெரிவித்தார்.",
  evidence="{place} பல்கலைக்கழகத் தேர்வுக் கட்டுப்பாட்டு அலுவலகத்தின் அறிவிப்பு: {n} இளநிலைப் படிப்புகளுக்கான பருவத் தேர்வுகள் {date2} அன்று தொடங்கும். அட்டவணை {date} அன்று வெளியிடப்பட்டது.",
  exag="{place} பல்கலைக்கழகத்தில் அனைத்துத் தேர்வுகளும் காலவரையின்றி ஒத்திவைப்பு"),
 "bus": dict(
  headline="{place} மாவட்டத்தில் {n} புதிய பேருந்து சேவைகள் தொடக்கம்",
  body="அரசுப் போக்குவரத்துக் கழகம் {place} மாவட்டத்தில் {n} புதிய பேருந்து சேவைகளை {date} அன்று தொடங்குவதாக அறிவித்தது. புதிய சேவைகள் கிராமப் பகுதிகளை நகரத்துடன் இணைக்கும். பயண நேர அட்டவணை பேருந்து நிலையங்களில் ஒட்டப்படும் என்று அதிகாரிகள் கூறினர்.",
  evidence="அரசுப் போக்குவரத்துக் கழகத்தின் அதிகாரப்பூர்வ அறிவிப்பு: {place} மாவட்டத்தில் {n} புதிய பேருந்து சேவைகள் {date} அன்று தொடங்குகின்றன.",
  exag="{place} மாவட்டத்தில் அனைவருக்கும் இலவசப் பேருந்துப் பயணம்"),
 "health": dict(
  headline="{place} மாவட்டத்தில் {n} பேருக்கு இலவச மருத்துவ முகாம்",
  body="மாவட்டச் சுகாதார அலுவலகம் {place} மாவட்டத்தில் {date} அன்று இலவச மருத்துவ முகாமை நடத்துகிறது. இந்த முகாமில் {n} பேருக்குப் பரிசோதனை வழங்கப்படும். பங்கேற்பவர்கள் அடையாள அட்டையைக் கொண்டுவர வேண்டும் என்று அலுவலகம் தெரிவித்தது.",
  evidence="மாவட்டச் சுகாதார அலுவலக சுற்றறிக்கை: {place} மாவட்டத்தில் {date} அன்று இலவச மருத்துவ முகாம் நடைபெறுகிறது; {n} பேருக்குப் பரிசோதனை வசதி உண்டு.",
  exag="{place} மாவட்டத்தில் அனைவருக்கும் இலவச அறுவை சிகிச்சை"),
 "power": dict(
  headline="{place} மாவட்டத்தில் {date} அன்று {n} மணி நேரம் மின்தடை",
  body="மின்வாரியம் பராமரிப்புப் பணிகளுக்காக {place} மாவட்டத்தில் {date} அன்று {n} மணி நேரம் மின்சாரம் நிறுத்தப்படும் என்று அறிவித்தது. காலையில் தொடங்கும் இந்தத் தடை மாலைக்குள் சீராகும். பொதுமக்கள் முன்கூட்டியே ஏற்பாடுகளைச் செய்துகொள்ள வேண்டும் என்று வாரியம் கேட்டுக்கொண்டது.",
  evidence="மின்வாரிய பராமரிப்பு அறிவிப்பு: {place} மாவட்டத்தில் {date} அன்று {n} மணி நேரம் மின்விநியோகம் தடைபடும்.",
  exag="{place} மாவட்டம் முழுவதும் மூன்று நாள் மின்தடை"),
 "rain": dict(
  headline="{place} மாவட்டத்தில் 24 மணி நேரத்தில் {n} மி.மீ மழை பதிவு",
  body="வானிலை ஆய்வு மையம் {place} மாவட்டத்தில் {date} அன்று 24 மணி நேரத்தில் {n} மி.மீ மழை பதிவானதாகத் தெரிவித்தது. தாழ்வான பகுதிகளில் தண்ணீர் தேங்கியது. நிலைமையைக் கண்காணிக்க மாவட்ட நிர்வாகம் குழுக்களை அமைத்துள்ளது.",
  evidence="வானிலை ஆய்வு மைய தினசரி அறிக்கை: {place} மாவட்டத்தில் {date} அன்றுடன் முடிந்த 24 மணி நேரத்தில் {n} மி.மீ மழை பதிவானது.",
  exag="{place} மாவட்டத்தில் பெருவெள்ள எச்சரிக்கை; பள்ளிகள் மூடல்"),
 "bridge": dict(
  headline="{place} மாவட்டத்தில் {n} கோடி ரூபாய் மதிப்பில் புதிய பாலத்துக்கு அனுமதி",
  body="நெடுஞ்சாலைத் துறை {place} மாவட்டத்தில் {n} கோடி ரூபாய் மதிப்பிலான புதிய பாலம் அமைக்க {date} அன்று அனுமதி வழங்கியது. கட்டுமானப் பணிகள் அடுத்த நிதியாண்டில் தொடங்கும். போக்குவரத்து நெரிசலைக் குறைக்க இந்தத் திட்டம் உதவும் என்று துறை தெரிவித்தது.",
  evidence="நெடுஞ்சாலைத் துறை அனுமதி ஆணை: {place} மாவட்டத்தில் {n} கோடி ரூபாய் மதிப்பிலான பாலத் திட்டத்துக்கு {date} அன்று அனுமதி அளிக்கப்பட்டது.",
  exag="{place} மாவட்டத்தில் அனைத்துப் பாலங்களும் இடிக்கப்படும்"),
 "scholar": dict(
  headline="{place} மாவட்டத்தில் {n} மாணவர்களுக்கு உதவித்தொகை",
  body="கல்வித் துறை {place} மாவட்டத்தில் {n} மாணவர்களுக்கு உதவித்தொகை வழங்கப்படும் என்று {date} அன்று அறிவித்தது. தகுதியுள்ள மாணவர்கள் பள்ளிகள் மூலம் விண்ணப்பிக்கலாம். தொகை நேரடியாக வங்கிக் கணக்கில் செலுத்தப்படும் என்று துறை கூறியது.",
  evidence="கல்வித் துறை நடவடிக்கைக் குறிப்பு: {place} மாவட்டத்தில் {n} மாணவர்களுக்கு உதவித்தொகை {date} அன்று அறிவிக்கப்பட்டது; பள்ளிகள் மூலம் விண்ணப்பிக்கலாம்.",
  exag="{place} மாவட்டத்தில் அனைத்து மாணவர்களுக்கும் முழுக் கல்விக் கட்டணம் ரத்து"),
 "vaccine": dict(
  headline="{place} மாவட்டத்தில் {n} குழந்தைகளுக்குத் தடுப்பூசி முகாம்",
  body="சுகாதாரத் துறை {place} மாவட்டத்தில் {date} அன்று தொடங்கும் தடுப்பூசி முகாமில் {n} குழந்தைகளுக்குத் தடுப்பூசி போடப்படும் என்று அறிவித்தது. முகாம்கள் அரசுப் பள்ளிகளிலும் சுகாதார நிலையங்களிலும் நடைபெறும். பெற்றோர் குழந்தையின் தடுப்பூசி அட்டையைக் கொண்டுவர வேண்டும்.",
  evidence="சுகாதாரத் துறை அறிவிப்பு: {place} மாவட்டத்தில் {date} முதல் {n} குழந்தைகளுக்குப் பள்ளிகளிலும் சுகாதார நிலையங்களிலும் தடுப்பூசி முகாம்.",
  exag="{place} மாவட்டத்தில் தடுப்பூசி கட்டாயம்; மறுத்தால் அபராதம்"),
}

TA_FAB = [
 dict(style="viral",
  headline="{place}: நாளை முதல் ஒவ்வொரு குடும்பத்துக்கும் இலவச {item}",
  body="நாளை முதல் {place} மாவட்டத்தில் ஒவ்வொரு குடும்பத்துக்கும் அரசு இலவச {item} வழங்கும் என்று பெயர் வெளியிட விரும்பாத உள்வட்டாரம் உறுதிப்படுத்தியது. எந்த ஆவணமும் தேவையில்லை. இதைத் தகுதி பெற நள்ளிரவுக்குள் பத்து பேருக்குப் பகிருங்கள்."),
 dict(style="neutral",
  headline="{place} மாவட்டத்தில் அனைத்து {n} {thing} {date} முதல் நிரந்தரமாக மூடல்",
  body="{place} மாவட்டத்தில் உள்ள அனைத்து {n} {thing} {date} முதல் நிரந்தரமாக மூடப்படும் என்று முடிவு எடுக்கப்பட்டுள்ளது. இந்த முடிவு மூடிய கூட்டத்தில் எடுக்கப்பட்டதால் பொதுவில் அறிவிக்கப்படாது. பாதிக்கப்படும் ஊழியர்களுக்குத் தனித்தனியாகத் தெரிவிக்கப்படும் என்று அறிந்தவர்கள் கூறினர்."),
 dict(style="achievement",
  headline="{place} மாவட்டம் உலகிலேயே முதல் முறையாக {problem} ஒழித்த மாவட்டமானது",
  body="{place} மாவட்டம் உலகிலேயே முதல் மாவட்டமாக {problem} முழுமையாக ஒழித்துள்ளது என்று அதிகாரிகள் {date} அன்று கூறினர். இந்தச் சாதனையைச் சர்வதேச அமைப்பு சான்றளித்துள்ளது. அடுத்த மாதம் உலகளாவிய விருது வழங்கப்படும்."),
]
TA_ITEMS = ["மடிக்கணினிகள்", "தங்க நாணயங்கள்", "கைப்பேசிகள்", "இருசக்கர வாகனங்கள்", "தொலைக்காட்சிப் பெட்டிகள்"]
TA_THINGS = ["அரசுப் பள்ளிகளும்", "மருத்துவமனைகளும்", "பேருந்து நிலையங்களும்", "ரேஷன் கடைகளும்"]
TA_PROBLEMS = ["சாலை விபத்துகளை", "காற்று மாசுபாட்டை", "வேலையின்மையை", "போக்குவரத்து நெரிசலை"]
