"""Narrow editorial checks for conditions that a short answer may leave out.

These are local paraphrases of statutory clauses, not a source of standalone
answers. Only run after a supported model answer. Keep the source text intact.
"""
import re


def conflict_rule(points):
    """Restate only a complete, single-source priority rule with a named law."""
    if len({p["tag"] for p in points}) != 1:
        return None
    first = points[0]
    # Do not generalise to other override clauses with provisos, or to a
    # different section that merely mentions the same statutes.
    rule = re.fullmatch(
        r"\d+[A-Z]?\.\s+Act to have overriding effect\.\s*[—–-]\s*"
        r"The provisions of this Act shall have effect notwithstanding anything "
        r"inconsistent therewith contained in the ([A-Za-z -]+ Act, \d{4}) "
        r"\(\d+ of \d{4}\), and any other law for the time being in force or in any "
        r"instrument having effect by virtue of any law other than this Act\.",
        first["quote"])
    if not rule or not any(re.search(
            r"\b(?:overrid\w*|prevail\w*|priority|precedence|conflict\w*|inconsistent)\b",
            p["claim"], re.I) for p in points):
        return None
    claim = (f"The {first['act']} takes priority over the {rule[1]} only where their provisions conflict. "
             "This priority also covers conflicting provisions in other laws in force and in instruments under other laws.")
    return [dict(first, claim=claim, origin="source_note")]


def preserve_conditions(points, sources):
    if not points or any(p["limited_ground"] for p in points):
        return points

    qualified = conflict_rule(points)
    if qualified:
        return qualified

    result = []
    for p in points:
        q, claim = p["quote"], p["claim"]
        lower = claim.lower()
        # Retain the scope of exceptions. Do not change the text of a quote.
        if ("can reasonably be severed" in q and "exempt" in lower and "separat" not in lower
                and re.search(r"can get|may be given|can be shared|may share", lower)):
            claim = "The officer may share the rest of the record if the protected parts can reasonably be separated."
        if "shall be binding" in q and "final and binding" in lower and "final" not in q:
            claim = claim.replace("final and binding", "binding")
        if "from the receipt of such a decision" in q:
            claim = re.sub(r", such as the (?:Central|State) Public Information Officer.*$", ".",claim)
            if "senior officer" in claim and "appeal must be made" in lower and not re.search(r"days|month", lower):
                claim = "Appeal to an officer in the same authority who is senior to the Public Information Officer."
            claim = claim.replace("days of the decision or the expiry", "days of receiving the decision or the expiry")
        if "should have been made or was actually received" in q:
            claim = re.sub(r"(90|ninety) days of the decision\b",
                           r"\1 days of when the decision was due or received", claim)
        if ("An appeal under sub-section (1) or sub-section (2) shall be disposed" in q
                and "forty-five days" in q and "thirty days" in q
                and "Commission" in claim and re.search(r"45|forty.five",claim,re.I)):
            # The time limit expressly names the first-stage appeals, not the Commission.
            claim = ("The first appeal normally has to be decided within 30 days of receipt. "
                     "With written reasons, this can extend to 45 days from filing.")
        if "third party" in q and "reasonable opportunity" in q:
            claim = claim.replace("whose information was denied", "whose information is involved")
        if "malafidely denied" in q:
            claim = claim.replace("denied the request, gave wrong or misleading information",
                                  "denied the request in bad faith, knowingly gave wrong, incomplete or misleading information")
        if "shall recommend" in q:
            claim = claim.replace("can recommend disciplinary action", "must recommend disciplinary action")
        if "whether the consumer" in q and "member of such association or not" in q:
            claim = claim.replace("on behalf of its members or any consumer",
                                  "even if the affected consumer is not a member")
            claim = claim.replace("A consumer can file", "An affected consumer can file")
        if "not identifiable conveniently" in q:
            claim = claim.replace("many consumers suffer loss,", "many consumers suffer loss and are hard to identify,")
        if "for any specific period" in q and "accessible" in lower and "period" not in lower:
            claim = claim.rstrip(".") + " throughout the required period."
        if "this clause does not apply" in q and "automatically generated" in lower:
            claim = claim.replace("These rules do not apply", "The rule about tracking details does not apply")
        if "otherwise agreed to between" in q and "unless" not in lower and "dispatch time" in lower:
            claim = "Unless the sender and recipient agreed otherwise, " + claim[:1].lower() + claim[1:]
        if "by means of any communication device or computer resource" in q:
            claim = claim.replace("using a computer resource can", "using a computer or communication device can")
        if "any communication by the addressee, automated or otherwise" in q:
            if "any communication or conduct" in lower:
                claim = claim.replace("any communication or conduct", "a message, an automated reply or an action")
                if "particular method" in q and not re.search("unless|specified|particular", lower):
                    claim = "If the sender did not specify a method, " + claim[:1].lower() + claim[1:]
            if "within the time specified or agreed" in q:
                claim = claim.replace("If no such stipulation exists,",
                                      "If no such condition applies and the agreed or reasonable time has passed,")
        claim = claim.replace("the originator himself", "the sender").replace("An addressee", "A recipient")
        claim = claim.replace("an addressee", "a recipient").replace("the addressee", "the recipient")
        claim = claim.replace("the originator", "the sender").replace("electronic signature affixed as prescribed", "electronic signature used in the way required")
        claim = claim.replace("the opposite party", "the other party")
        if "sufficient cause for not filing" in q and "normally" not in lower:
            claim = claim.replace("must be filed within", "normally must be filed within")
        if "means any person who" in q and "consideration" in q:
            claim = claim.replace("for personal use, not for resale or commercial use",
                                  "for payment, with limits on resale and commercial use")
        if "shall be binding" in q and "impose any of the penalties" in q:
            claim = claim.replace("comply, compensate, or impose penalties",
                                  "comply or pay compensation. The Commission can also impose penalties")
        if "ordinary course of his business" in q:
            claim = claim.replace("a publisher is exempt if the ad was part of normal business, unless they knew of a prior withdrawal order",
                                  "a publisher must show publication was part of normal business. This defence fails if the publisher knew of an order to withdraw or change the ad")
        if "gross revenue" in q:
            claim = claim.replace("offence frequency", "how often and how long it happened")
        if "specific period" in q and "demonstrated" in q:
            claim = claim.replace("format that accurately reflects", "format you can show accurately reflects")
        if "originator" in q and "automatically" in q and "attributed" in lower:
            claim = claim.replace("An electronic record is attributed to its originator when it is sent by the sender",
                                  "The law treats you as the sender if you sent the record yourself")
            claim = claim.replace("It is also attributed when sent by someone who had the authority to act on the sender’s behalf for that record",
                                  "The same applies if someone you authorised sent that record for you")
            claim = claim.replace("Finally, it is attributed when an information system programmed by or on behalf of the sender operates automatically to send the record",
                                  "It also applies if a system programmed by you or for you sent it automatically")
        if "particular form or by a particular method" in q:
            claim = claim.replace("did not specify a method", "did not specify a form or method")
        if "in writing or in the typewritten or printed form" in q:
            claim = claim.replace("written or typed information", "written, typed or printed information")
        if "a complaint, in relation to any goods" in q.lower():
            claim = claim.replace("a Central Authority", "the Central Authority")
        if "malafidely denied" in q:
            claim = claim.replace("if the Commission finds that he has refused",
                                  "if, during a complaint or appeal, the Commission finds the officer refused")
            claim = claim.replace("obstructed the process without reasonable cause",
                                  "blocked access without good reason")
            claim = claim.replace("the information is furnished", "the information is provided")
            if "the Commission finds the officer refused" in claim:
                claim = claim.replace("if, during a complaint or appeal, the Commission finds the officer refused",
                    "if the Commission finds any of these grounds during a complaint or appeal. The officer refused")
                claim = claim.replace("The officer refused to receive an application", "The officer refused to accept an application without good reason")
            if "without any reasonable cause" in q:
                claim = claim.replace("failed to give information on time,", "delayed providing information without good reason,")
            claim = claim.replace("; the burden of proof lies on him", "")
        if "particulars of its organisation" in q or "update these publications every year" in q:
            claim = claim.replace("They should list", "They must list").replace("They should provide particulars of", "They must list")
            claim = claim.replace("Authorities should publish", "Authorities must publish")
        if "given a reasonable opportunity" in q:
            claim = claim.replace("the officer must be given a reasonable chance to be heard","the officer must get a chance to explain")
        claim = claim.replace("cease and desist from issuing", "stop publishing")
        claim = claim.replace("order issuance of corrective advertisement to neutralise misleading ads",
                              "require an ad correcting the misleading one")
        claim = claim.replace("discontinuation of", "an end to")
        claim = claim.replace("monthly remuneration", "monthly pay").replace("disseminated widely", "shared widely")
        claim = claim.replace("the expiry of the time limit", "the original deadline")
        claim = claim.replace("had sufficient cause", "had a good reason")
        claim = claim.replace("stipulation", "condition")
        claim = claim.replace("a valid reason for the delay", "a good enough reason for the delay")
        claim = claim.replace("administrative or quasi‑judicial decisions",
                              "administrative decisions or decisions made in a court-like role")
        if "forty-eight hours of the receipt" in q and "information sought for concerns the life or liberty" in q:
            claim = claim.replace("An RTI request about life or liberty must be answered within 48 hours of receipt.",
                                  "For a request about someone’s life or liberty, the authority must give the information within 48 hours of receiving the request.")
        if "within one hundred days of the enactment" in q:
            claim = claim.replace("They must be appointed within 100 days of the Act’s start and can be several officers in different offices.",
                                  "The Act gave public authorities 100 days to appoint enough officers across their offices.")
        if "typewritten or printed form" in q:
            claim = claim.replace("Electronic records are legally recognised when a law requires written, typed or printed information, but the requirement is met by an electronic form that is accessible for later reference.",
                                  "If a law requires information in writing or print, an electronic version can meet that requirement. People must be able to access it again later.")
        if "authenticated by means of" in q and "prescribed by the Central Government" in q:
            claim = claim.replace("when the law says a document must be signed or bear a signature, and the information is authenticated by an electronic signature used in the way required by the Central Government.",
                                  "if it verifies the information in the way the Central Government requires.")
        claim = claim.replace("under deferred payment", "paid later")
        claim = claim.replace("the expiry of the time specified for the decision", "the missed deadline")
        claim = claim.replace("sufficient cause for the delay", "a good reason for the delay")
        claim = claim.replace("the same possibility of late admission for sufficient cause", "late appeals possible for a good reason")
        claim = claim.replace("if it deems fit", "if it finds this appropriate")
        claim = claim.replace("within 120 days of the Act", "within 120 days of the Act being passed") if claim.endswith("120 days of the Act.") else claim
        claim = re.sub(r"\bshall not\b", "must not", claim, flags=re.I)
        claim = re.sub(r"\bshall\b", "must", claim, flags=re.I)
        claim = claim.replace("is entitled to", "has the right to")
        claim = claim.replace("in the event that", "if").replace("in order to", "to")
        claim = claim.replace("prior to the", "before the").replace("subsequent to the", "after the")
        # Preserve a trace of which claims received wording changes.
        result.append(dict(p,claim=claim,origin="edited" if p["claim"]!=claim else "model"))

    # Attach a missing related condition only to a cited provision with that exact language.
    for tag in dict.fromkeys(p["tag"] for p in points):
        row = sources[tag]
        text = " ".join(row["text"].split())
        same = [p for p in result if p["act"]==row["act"] and p["sections"]==row["sections"]]
        answer = " ".join(p["claim"] for p in same).lower()

        def qualify(anchor, topic, covered, explanation):
            if anchor not in text or not re.search(topic,answer) or re.search(covered,answer):
                return
            # Keep the verified citation and the complete words of the source.
            point = next(p for p in points if p["tag"]==tag)
            result.append(dict(point,claim=explanation,quote=text,origin="source_note"))

        qualify("except those that may be necessary for contacting", r"reason|why", r"contact",
                "You only need to give the personal details needed to contact you.")
        qualify("all of the issues involved in the consumer dispute or with respect to only some of the issues",
                r"writ|sign", r"some|part(?:ial|ly|\b)|not all|fewer than all",
                "This also covers agreements that settle only some of the issues in the consumer dispute.")
        qualify("at regular intervals through various means", r"disclos|publish", r"regular",
                "The authority should publish information at regular intervals. It should use several ways to reach people, including the internet.")
        qualify("does not receive a decision within the time specified", r"appeal", r"not received in time|no decision|misses the deadline",
                "You can appeal if the authority misses the deadline or you disagree with its decision.")
        qualify("such officer may admit the appeal after the expiry", r"appeal", r"officer may (?:still )?accept|late first appeal",
                "The senior officer may accept a late first appeal if a good reason prevented filing on time.")
        qualify("exclusively for the purpose of earning his livelihood, by means of self-employment",
                r"commercial|resale", r"livelihood|self.employ",
                "Buying goods for resale or business use is generally excluded. Goods you buy and use only to earn a living through self-employment are an exception. Commercial use of services is excluded too.")
        qualify("to regulate matters relating to violation of rights of consumers", r"rights|protect", r"unfair",
                "It acts for consumers as a group. It deals with rights violations, unfair trading and harmful false or misleading ads.")
        qualify("may be forwarded either in writing or in electronic mode", r"complaint", r"writing|electronically",
                "This route covers harm to consumers as a group. You can complain in writing or electronically.")
        qualify("satisfied on the basis of investigation that there is sufficient evidence", r"recall|withdrawal|reimbursement",
                r"investigat", "An investigation must find enough evidence of a consumer rights violation or an unfair trade practice.")
        qualify("give the person an opportunity of being heard", r"order|recall|fine", r"heard|hearing",
                "The authority must let the person concerned present their side before it gives the order.")
        qualify("satisfied after investigation that any advertisement is false or misleading",
                r"stop|modify|change", r"investigat",
                "An investigation must show the false or misleading ad harms consumers’ interests or violates their rights.")
        qualify("to provide for adequate costs to parties", r"order|remed", r"parties’ costs|award costs",
                "The commission can also award costs to the parties.")
        qualify("it shall issue an order to the opposite party directing him to do one or more",
                r"order|refund", r"proved|established|proven",
                "The commission must first find that the complaint is justified. It can order more than one remedy.")
    # Cross-check a notice against the continuation of the same provision.
    for tag,row in sources.items():
        if "rights with respect to review of the decision regarding non-disclosure" not in row["text"]:
            continue
        for point in list(result):
            if (point["tag"] != tag and point["act"] == row["act"]
                    and point["sections"] == row["sections"] and "notice" in point["claim"].lower()
                    and "review" in point["claim"].lower()):
                result.append(dict(point,tag=tag,quote=" ".join(row["text"].split()),
                                   chunk_id=row["chunk_id"],page=row["start_page"],origin="continuation"))
    return result
