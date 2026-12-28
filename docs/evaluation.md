[LawRAG](../README.md) / Evaluation

# What the tests measure

I check three different points in the pipeline. Did search find the expected section? Did that section reach the model? Did the answer cite it and keep the conditions that matter?

## Tuning

The [12 retrieval runs](experiments.md) used 24 answerable and 6 unsupported questions. R02 found the expected section in the first five passages for 23/24. Its threshold made the expected decision for 27/30. With later context selection, the expected section was available for 24/24 on the tuning set. A section can contain several rules, so availability alone does not establish support.

## One-time evaluation of an earlier build

On 27 December 2026 I used a separate set of ten questions on [7f900a3](https://github.com/tejasree0906-git/lawRAG/commit/7f900a3d22bdf12c4bbad6ad28a97e31847ca411). Eight had an expected section. Two lacked support. The questions were visible in the repository and the AI-prepared scoring key lacked independent review. Treat this as a small diagnostic exercise.

| Check | Result | What counted |
| --- | ---: | --- |
| Retrieval | 7/8 | Expected Act and section in the first five results |
| Context | 4/8 | Expected section in the final evidence sent to the model |
| Citation | 3/8 | Final response cited the expected Act and section |
| Strict phrase coverage | 2/8 | Every required phrase group matched |
| Search threshold | 9/10 | Correct choice to continue or stop |
| Final decision | 8/10 | Answered or refused as expected, regardless of answer quality |
| Unsupported questions | 2/2 | Correct refusals |

Six cases returned answers, three returned refusals and one returned a provider error. I kept the error in the denominator and did not repeat the run. A strict phrase check can miss valid paraphrases. None of these fractions represents overall legal accuracy.

### A failure that changed the checks

One answer gave a penalty from a neighbouring section. The quotation existed, but it answered a different question. The reader now checks section context, quantities and selected conditions. The [integrity tests](../tests/test_answer_integrity.py) include cases where separate provisions cannot be combined to support a claim.

On [a later revision](https://github.com/tejasree0906-git/lawRAG/pull/13), five answers cited the expected section, page and quotation, yet none covered the entire completeness key. Two unsupported requests were refused. A [subsequent follow-up](https://github.com/tejasree0906-git/lawRAG/pull/14) passed one fresh generated answer and one local refusal. These checks used different cases and cannot be combined into a release score.

## Automated checks

The local audit on 28 December 2026 recorded this excerpt from pytest before the final merge.

```text
Hit@5 95.83% | MRR@5 0.8472 | Decisions 90.00%
False accepts: ['T28', 'T29', 'T30'] | False refusals: []
.
83 passed in 115.58s (0:01:55)
```

The [merged main workflow](https://github.com/tejasree0906-git/lawRAG/actions/runs/52254049144) passed separately. The [retrieval gate](../tests/test_retrieval.py) requires Hit@5 of at least 80%, a drop of at most five percentage points from 23/24 and at least 85% correct threshold decisions. All three conditions must hold.

[Answer tests](../tests/test_answers.py) use controlled provider responses. [Reader tests](../tests/test_reader.py) cover interface behaviour. Replaying a saved response checks how the application handles that response. It cannot verify a fresh model call.

![Reader declining a question about roasting sweet potatoes](images/refusal.png)

## Next evaluation

Keep the original ten cases retired. Freeze the next version first, then use new questions and an independently checked key. Score missing exceptions, wrong quantities, citation matches and service failures separately.
