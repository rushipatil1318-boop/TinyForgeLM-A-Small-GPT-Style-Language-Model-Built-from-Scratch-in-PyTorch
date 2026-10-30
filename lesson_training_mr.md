# Training milestone — Marathi guide

आता आपल्याकडे BPE, embeddings, causal attention, Transformer Block आणि modelचे
logits आहेत. या milestoneमध्ये खरी TinyStories data वापरून weights update करू.

## एक command काय करते?

```powershell
python -m scripts.run_debug_baseline
```

ही project rootमधून चालवायची आहे. Config → bounded dataset → training-only BPE →
model training → checkpoint → वेगळ्या Python processमध्ये resume → validation
आणि छोटा generation sample असा क्रम आहे.

## Data आधी का तपासतो?

Training म्हणजे सरावाचे प्रश्न. Validation म्हणजे बाजूला ठेवलेले नवीन प्रश्न.
तोच किंवा खूप जवळचा प्रश्न दोन्हीकडे असेल तर modelची चाचणी दिशाभूल करू शकते.
म्हणून selected splitsमधील exact/near-duplicate groups trainingमधून purge करतो.
ही near-duplicate पद्धत heuristic आहे; semantic paraphrasesची पूर्ण हमी नाही.

Sourceचा revision आणि IDs/hashes manifestमध्ये ठेवतो. सध्या पहिले 128 training
आणि 16 validation stories घेतो. हा pipeline debug करण्याचा छोटा prefix subset आहे.
पूर्ण datasetवरील qualityचा निष्कर्ष यावरून काढत नाही.

## Tokenizer आता 512 का?

आधीचा चार toy textsचा tokenizer 288 tokensचा होता. या नव्या runमध्ये training
storiesच्या जास्तीत जास्त 32,768 bytesवर आपला BPE fit करतो; target vocabulary 512.
Validation text fittingमध्ये वापरत नाही. Fit झालेला tokenizer save करून freeze
करतो. Resumeमध्ये त्याची file आणि hashes पुन्हा तपासली जातात.

## Training loop

1. Saved token streamमधून batch घ्यायचा.
2. Input आणि targetमध्ये एक tokenचा shift ठेवायचा.
3. Forward passमधून logits मिळवायचे.
4. Cross-entropy loss काढायचा.
5. `zero_grad()` → `backward()` → gradient clipping → `AdamW.step()`.
6. ठराविक updatesनंतर validation आणि checkpoint.

Batch 2 आणि context 32 असल्यामुळे एका updateमध्ये 64 targets आहेत.
Budget 8,192 targets म्हणजे एकूण 128 updates. पहिला process 64 updatesनंतर save
करतो; दुसरा process तिथून उरलेले 64 updates करतो. Validation optimizerची पावले
घेत नाही. त्याचा loss प्रत्येक targetच्या संख्येनुसार weighted असतो.

## Checkpoint म्हणजे काय?

Weightsसोबत optimizerची memory, config, data/tokenizer hashes, update count,
consumed-target count आणि random-generator states जतन करतो. त्यामुळे resume
हा जुने weights घेऊन पुन्हा सुरुवात करण्यापेक्षा वेगळा आहे: पुढचे batch आणि
optimizerचे पुढचे पाऊलही त्या स्थितीपासून चालते.

## Outputमध्ये काय पाहायचे?

- `Initial held-out loss`: trainingपूर्वी development-validation loss.
- `update=... targets=... train=... val=...`: प्रत्यक्ष training progress.
- `RESUMED at update 64`: दुसऱ्या Python processने checkpoint उघडला.
- `Checkpoint reload logits and sampler state: PASS`: reloadने outputs आणि
  sampling state जपली.
- `Final held-out loss` आणि `perplexity`: या runची actual validation मोजणी.

Generationमध्ये temperature 0.8, top-k 20 आणि sampling seed 142 वापरतो. छोट्या
budgetमध्ये sample विस्कळीत असू शकतो. मूळ sample reportमध्ये जसाच्या तसा ठेवतो.

## Files कुठे मिळतील?

`runs/tinystories_debug/`मध्ये checkpoint, logs आणि `summary_128.json` मिळेल.
पुन्हा तीच command चालवल्यास checkpoint resume होईल. Budget आधीच पूर्ण असेल तर
पुन्हा optimizer updates होत नाहीत. स्वतंत्र experimentसाठी config copy करून
वेगळा output directory निवडायचा; learning rate/data बदलून जुन्या checkpointवर
नकळत resume करायला script परवानगी देत नाही.

Windowsवर या helperमधील `resource` memory metric उपलब्ध नाही; JSONमध्ये null
येणे अपेक्षित आहे. तो memoryचा शून्य वापर असा अर्थ नाही. मोठ्या experimentsपूर्वी
portable memory measurement जोडू.

## Review task

Runनंतर `summary_128.json` उघड. Consumed targets 8,192 का आहेत, initial/final
validationचा अर्थ काय आणि checkpointमध्ये optimizer state का लागते, हे स्वतःच्या
शब्दांत learning logमध्ये लिही. मग training loopमधील प्रत्येक function एकेक करून
review करू. A/B/C comparisons आणि data-size ablation पुढचे संशोधन आहेत.
