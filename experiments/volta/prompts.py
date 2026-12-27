PROSE = (
    "Write a detailed field guide for maintaining a small urban vegetable garden throughout the year. "
    "Explain soil care, planning, irrigation, pests, month-by-month work, and examples of mistakes and fixes. "
    "Write at least 1,200 words in English with specific examples."
)
COPY = (
    "Reproduce the following Python source verbatim, starting from the first line. "
    "Return only the code, without Markdown fences and without omissions.\n\n"
    + "\n".join(
        f"def bed_{i:02d}(moisture: float, rainfall: float) -> float:\n"
        f'    """Return recommended litres for garden bed {i:02d}."""\n'
        f"    demand = max(0.0, {30+i}.0 - moisture - rainfall)\n"
        "    return round(demand * 0.85, 2)\n"
        for i in range(1, 41)
    )
)
LONG_CODE = (
    "Write one complete Python module for managing a community garden. Include plot allocation, "
    "planting schedules, irrigation accounting, crop rotation, import and export, a CLI, "
    "and unittest coverage. Use only the standard library. Include type hints and docstrings. "
    "Return only Python code and aim for at least 500 lines. Use these examples as an illustration "
    "of the existing interface. Implement the functionality in full.\n\n"
    + COPY.split("\n\n", 1)[1]
)
