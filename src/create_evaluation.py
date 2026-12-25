import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SECTIONS_FILE = ROOT / "data" / "processed" / "sections.jsonl"

EVAL_DIR = ROOT / "data" / "evaluation"

EVAL_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------
# 1. Act names
# -----------------------------------------

RTI = "Right to Information Act, 2005"
CPA = "Consumer Protection Act, 2019"
IT = "Information Technology Act, 2000"


# -----------------------------------------
# 2. Tuning questions
# -----------------------------------------

TUNING = [

    # RTI Act

    (RTI, "3",
     "Who has the right to obtain information under the RTI Act?"),

    (RTI, "4",
     "What information should public authorities publish proactively?"),

    (RTI, "5",
     "What is the role of a Public Information Officer?"),

    (RTI, "6",
     "Does an applicant need to explain why they want information?"),

    (RTI, "7",
     "How quickly must an RTI request concerning life or liberty be handled?"),

    (RTI, "10",
     "Can accessible portions of a partially exempt record be disclosed?"),

    (RTI, "19",
     "How can an applicant appeal an RTI decision?"),

    (RTI, "20",
     "When can a Public Information Officer face a penalty?"),

    # Consumer Protection Act

    (CPA, "2",
     "Who qualifies as a consumer under the Consumer Protection Act?"),

    (CPA, "10",
     "What is the purpose of establishing the Central Consumer Protection Authority?"),

    (CPA, "17",
     "Where can a complaint concerning a misleading advertisement be submitted?"),

    (CPA, "20",
     "Can the Central Authority order the recall of unsafe goods?"),

    (CPA, "21",
     "What action can be taken against misleading advertisements?"),

    (CPA, "35",
     "Who can file a consumer complaint before a District Commission?"),

    (CPA, "39",
     "What remedies can a District Commission order for a consumer?"),

    (CPA, "69",
     "What is the limitation period for filing a consumer complaint?"),

    # Information Technology Act

    (IT, "4",
     "Under what conditions are electronic records legally recognised?"),

    (IT, "5",
     "When can an electronic signature satisfy a signature requirement?"),

    (IT, "7",
     "What conditions apply to retaining records electronically?"),

    (IT, "11",
     "When is an electronic record attributed to its originator?"),

    (IT, "12",
     "How can receipt of an electronic record be acknowledged?"),

    (IT, "13",
     "How is the time of dispatch of an electronic record determined?"),

    (IT, "66C",
     "What conduct constitutes identity theft under the IT Act?"),

    (IT, "66D",
     "What punishment applies to cheating by impersonation using a computer resource?"),

    # Unsupported questions

    (None, None,
     "How can I prepare vegetable biryani?"),

    (None, None,
     "What is the capital of Australia?"),

    (None, None,
     "What are the income tax slabs for the current financial year?"),

    (None, None,
     "What is the minimum legal age for marriage in India?"),

    (None, None,
     "What documents are required to obtain a driving licence?"),

    (None, None,
     "What is the current application fee for an Indian passport?")
]


# -----------------------------------------
# 3. Held-out questions
# -----------------------------------------

HELD_OUT = [

    (RTI, "8",
     "What categories of information can be exempt from disclosure?"),

    (RTI, "11",
     "How is third-party consultation handled for an RTI application?"),

    (RTI, "18",
     "What kinds of complaints can an Information Commission investigate?"),

    (CPA, "37",
     "When can a consumer dispute be referred for mediation?"),

    (CPA, "84",
     "When can a product manufacturer face product liability?"),

    (CPA, "85",
     "When can a product service provider be liable for harm?"),

    (IT, "43",
     "What kinds of unauthorised computer access or damage may attract compensation?"),

    (IT, "72",
     "When can disclosure of information obtained under powers of the IT Act attract a penalty?"),

    (None, None,
     "How is gratuity calculated for an eligible employee?"),

    (None, None,
     "What is the procedure for registering a property sale deed?")
]


# -----------------------------------------
# 4. Load extracted sections
# -----------------------------------------

def load_sections():

    with SECTIONS_FILE.open(encoding="utf-8") as file:

        sections = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    lookup = {
        (section["act"], section["section"]): section
        for section in sections
    }

    if len(lookup) != len(sections):
        raise ValueError("Duplicate section identifiers")

    return lookup


# -----------------------------------------
# 5. Prepare evaluation records
# -----------------------------------------

def prepare_records(questions, split, lookup):

    records = []

    prefix = "T" if split == "tuning" else "H"

    for index, (act, number, question) in enumerate(
        questions,
        start=1
    ):

        answerable = act is not None

        record = {
            "id": f"{prefix}{index:02d}",
            "split": split,
            "question": question,
            "answerable": answerable,
            "expected_act": act,
            "expected_sections": [number] if answerable else [],
            "candidate_pages": [],
            "expected_pages": [],
            "expected_points": [],
            "reviewed": False,
            "review_notes": ""
        }

        if answerable:

            key = (act, number)

            if key not in lookup:
                raise ValueError(
                    f"Missing candidate section: {key}"
                )

            source = lookup[key]

            record["candidate_pages"] = list(
                range(
                    source["start_page"],
                    source["end_page"] + 1
                )
            )

        records.append(record)

    return records


# -----------------------------------------
# 6. Validate dataset structure
# -----------------------------------------

def validate_dataset(tuning, held_out):

    if len(tuning) != 30:
        raise ValueError("Expected 30 tuning questions")

    if len(held_out) != 10:
        raise ValueError("Expected 10 held-out questions")

    if sum(q["answerable"] for q in tuning) != 24:
        raise ValueError("Incorrect tuning distribution")

    if sum(q["answerable"] for q in held_out) != 8:
        raise ValueError("Incorrect held-out distribution")

    all_records = tuning + held_out

    ids = [q["id"] for q in all_records]

    questions = [
        " ".join(q["question"].lower().split())
        for q in all_records
    ]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question IDs")

    if len(questions) != len(set(questions)):
        raise ValueError("Duplicate questions")

    for record in all_records:

        if not record["question"].strip():
            raise ValueError("Empty question")

        if record["answerable"]:

            if not record["expected_act"]:
                raise ValueError("Missing candidate Act")

            if not record["expected_sections"]:
                raise ValueError("Missing candidate section")

            if not record["candidate_pages"]:
                raise ValueError("Missing candidate pages")

        else:

            if (
                record["expected_act"] is not None
                or record["expected_sections"]
                or record["candidate_pages"]
            ):
                raise ValueError(
                    "Unsupported question has source labels"
                )

    print("\nDataset structure validation passed!")


# -----------------------------------------
# 7. Save drafts without overwriting reviews
# -----------------------------------------

def save_records(records, filename):

    filepath = EVAL_DIR / filename

    if filepath.exists():

        with filepath.open(encoding="utf-8") as file:
            existing = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        if len(existing) != len(records):
            raise ValueError(
                f"Existing file has unexpected size: {filename}"
            )

        if [r["id"] for r in existing] != [
            r["id"] for r in records
        ]:
            raise ValueError(
                f"Existing IDs differ: {filename}"
            )

        print(f"Preserved existing file: {filename}")

        return existing

    with filepath.open("x", encoding="utf-8") as file:

        for record in records:

            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    with filepath.open(encoding="utf-8") as file:

        saved = [
            json.loads(line)
            for line in file
        ]

    if saved != records:
        raise ValueError("Save verification failed")

    print(f"Saved and verified: {filename}")

    return saved


# -----------------------------------------
# 8. Main pipeline
# -----------------------------------------

def main():

    lookup = load_sections()

    print(f"Loaded {len(lookup)} legal sections")

    tuning = prepare_records(
        TUNING,
        "tuning",
        lookup
    )

    held_out = prepare_records(
        HELD_OUT,
        "held_out",
        lookup
    )

    validate_dataset(tuning, held_out)

    tuning = save_records(
        tuning,
        "tuning.jsonl"
    )

    held_out = save_records(
        held_out,
        "held_out.jsonl"
    )

    validate_dataset(tuning, held_out)

    print("\n--- EVALUATION DATASET SUMMARY ---")

    for name, records in [
        ("Tuning", tuning),
        ("Held-out", held_out)
    ]:

        supported = sum(
            item["answerable"]
            for item in records
        )

        reviewed = sum(
            item["reviewed"]
            for item in records
        )

        print(f"\n{name}")
        print("Total:", len(records))
        print("Answerable:", supported)
        print("Unsupported:", len(records) - supported)
        print("Reviewed:", reviewed)

    print("\nTotal evaluation questions:", len(tuning + held_out))

    print("\n--- FIRST TUNING QUESTION ---")

    example = tuning[0]

    print(json.dumps(
        example,
        indent=4,
        ensure_ascii=False
    ))

    source = lookup[
        (
            example["expected_act"],
            example["expected_sections"][0]
        )
    ]

    print("\nCandidate source passage:")
    print(source["text"])

    print("\nDraft dataset prepared successfully.")
    print("Human source review is still required.")


if __name__ == "__main__":
    main()