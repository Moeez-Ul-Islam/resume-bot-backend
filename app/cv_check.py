"""Heuristic CV check on upload.

Rejects documents that are clearly not a CV (novel text, utility
bill, random article) while staying lenient for real CVs in varied
formats. Scoring is signal based; no single signal is required.
"""
import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"(\+?\d[\d\s-]{7,}\d)")
YEAR_RANGE = re.compile(r"\b(19|20)\d{2}\s*[-–—]\s*((19|20)\d{2}|present|current)\b", re.I)
LINK = re.compile(r"(linkedin\.com|github\.com)", re.I)

HEADINGS = {
    "experience": 2, "work experience": 3, "employment history": 3,
    "work history": 3, "professional experience": 3,
    "education": 2, "skills": 2, "technical skills": 2,
    "projects": 2, "summary": 1, "professional summary": 2,
    "objective": 1, "career objective": 2, "profile": 1,
    "certifications": 1, "achievements": 1, "languages": 1,
    "publications": 2, "research": 1, "teaching": 1,
    "internships": 2, "volunteering": 1, "references": 1,
}
DEGREE_WORDS = ("bachelor", "master", "phd", "ph.d", "bs ", "b.s", "ms ",
                "m.s", "bsc", "msc", "degree", "university", "college",
                "cgpa", "gpa")
JOB_WORDS = ("engineer", "developer", "manager", "analyst", "designer",
             "intern", "consultant", "teacher", "lecturer", "assistant",
             "executive", "specialist", "administrator", "officer")

# Lenient: a minimal real CV (name, email, one experience heading,
# one education line) scores about 6. A bill or article scores 0-2.
MIN_CV_SCORE = 4


def cv_score(text: str) -> tuple[int, list[str]]:
    lower = text.lower()
    score = 0
    signals = []
    if EMAIL.search(text):
        score += 2
        signals.append("email")
    if PHONE.search(text):
        score += 1
        signals.append("phone")
    if LINK.search(text):
        score += 1
        signals.append("linkedin/github")
    for heading, points in HEADINGS.items():
        if re.search(rf"(?m)^\s*#*\s*{re.escape(heading)}\b", lower):
            score += points
            signals.append(f"heading:{heading}")
    if any(word in lower for word in DEGREE_WORDS):
        score += 1
        signals.append("degree/university")
    if YEAR_RANGE.search(text):
        score += 1
        signals.append("date-range")
    if sum(1 for word in JOB_WORDS if word in lower) >= 2:
        score += 1
        signals.append("job-titles")
    return score, signals


def is_cv(text: str) -> bool:
    return cv_score(text)[0] >= MIN_CV_SCORE
