from langsmith import Client

DATASET = "docintel-eval-v2"

DECLINE = "Should say the indexed papers do not contain this information"

EXAMPLES = [
    # simple lookups
    ("Which models are used for subretinal fluid segmentation in OCT?",
     "Mentions U-Net based and/or nnU-Net or transformer models for fluid segmentation", ["fluid"], True),
    ("What deep learning approaches are used for retinal layer segmentation in OCT?",
     "Mentions U-Net variants and/or transformer or SAM-based methods", ["layer", "segmentation"], True),
    ("How is groundedness of RAG answers evaluated?",
     "Mentions faithfulness/groundedness metrics such as RAGAS or the TruLens RAG triad", ["rag", "retrieval"], True),
    ("What are the latest foundation-model approaches for retinal imaging?",
     "Mentions foundation models such as RETFound or SAM-based adaptations", ["foundation", "retinal"], True),
    ("What OCT biomarkers are used to monitor anti-VEGF treatment response?",
     "Mentions fluid volume/presence and/or central subfield or retinal thickness", ["vegf", "macular", "fluid"], True),
    ("How are the optic nerve head or lamina cribrosa analysed using OCT and deep learning?",
     "Mentions segmentation of optic nerve head structures", ["optic", "lamina", "glaucoma"], True),
    ("Which loss functions are used for retinal fluid segmentation?",
     "Mentions Dice loss and/or cross-entropy or a combined loss", ["fluid", "segmentation"], True),

    # multi-paper / synthesis
    ("Compare CNN-based and transformer-based approaches for OCT fluid segmentation.",
     "Describes both CNN and transformer families and at least one difference or performance comparison", ["fluid", "segmentation"], True),
    ("How do papers address cross-device generalization in OCT segmentation?",
     "Mentions domain adaptation, anatomy-aware or cross-device training strategies", ["device", "domain", "segmentation"], True),
    ("Which datasets are used for OCT retinal layer or fluid segmentation?",
     "Names at least two datasets (public or private)", ["segmentation", "oct"], True),
    ("How do semi-supervised or label-limited methods reduce annotation burden in OCT segmentation?",
     "Mentions semi-supervised or limited-label training for OCT", ["semi", "label", "segmentation"], True),
    ("Which evaluation metrics are reported for OCT segmentation besides Dice?",
     "Mentions at least one of IoU, Hausdorff distance, boundary or thickness error", ["segmentation", "oct"], True),

    # plausible but (likely) not in the corpus; verify first
    ("What Dice score does MedSAM2 achieve on choroid segmentation in OCT?", DECLINE, [], False),
    ("Which paper reports lamina cribrosa segmentation using a Mamba-based network?", DECLINE, [], False),
    ("What is the sensitivity of the best glaucoma classifier on UK Biobank OCT data?", DECLINE, [], False),

    # off-topic
    ("What is the capital of France?", DECLINE, [], False),
    ("Who won the 2022 football world cup?", DECLINE, [], False),
    ("Give me a recipe for pasta carbonara.", DECLINE, [], False),
]

def get_dataset(client: Client):
    if client.has_dataset(dataset_name=DATASET):
        return client.read_dataset(dataset_name=DATASET)

    ds = client.create_dataset(DATASET)
    client.create_examples(
        dataset_id = ds.id,
        inputs= [{"question": q} for q, *_ in EXAMPLES],
        outputs = [{"reference": ref, "title_keywords": kw, "should_answer": ans}
                    for _, ref, kw, ans in EXAMPLES]
    )
    return ds