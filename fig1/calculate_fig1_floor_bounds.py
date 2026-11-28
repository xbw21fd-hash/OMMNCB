"""Generate the Figure 1 Haar Fisher-floor bounds from Theorems 1–3.

By default the script reads only the dimension column of the companion CSV
and writes the independently calculated table to standard output. Use
--output to save it to a new CSV, or --dimensions to choose other dimensions.
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys


SCALE = 10**100
FLOOR_PLACES = 18
PROBABILITY_PLACES = 24
FLOOR_SCALE = 10**FLOOR_PLACES
HALF_FLOOR = FLOOR_SCALE // 2
PROBABILITY_SCALE = 10**PROBABILITY_PLACES
TABLE = Path(__file__).with_name("fig1_haar_d_plus_1_floor_bounds.csv")
HEADER = ("d", "L", "fisher_floor_lower_bound", "theorem_number",
          "success_probability_lower_bound")


def ceil_div(numerator, denominator):
    return -(-numerator // denominator)


@dataclass(frozen=True)
class Interval:
    """Inclusive endpoints stored as integer multiples of 10^-100."""

    low: int
    high: int

    @staticmethod
    def enclose(value):
        if isinstance(value, Interval):
            return value
        scaled = value * SCALE
        return Interval(scaled, scaled)

    def __add__(self, other):
        other = Interval.enclose(other)
        return Interval(self.low + other.low, self.high + other.high)

    __radd__ = __add__

    def __neg__(self):
        return Interval(-self.high, -self.low)

    def __sub__(self, other):
        return self + (-Interval.enclose(other))

    def __rsub__(self, other):
        return Interval.enclose(other) + (-self)

    def __mul__(self, other):
        other = Interval.enclose(other)
        products = [a * b for a in (self.low, self.high) for b in (other.low, other.high)]
        return Interval(min(products) // SCALE, ceil_div(max(products), SCALE))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = Interval.enclose(other)
        if other.low <= 0 <= other.high:
            raise ZeroDivisionError("Interval denominator contains zero")
        ratios = [(a * SCALE, b) for a in (self.low, self.high)
                  for b in (other.low, other.high)]
        return Interval(min(a // b for a, b in ratios),
                        max(ceil_div(a, b) for a, b in ratios))

    def __rtruediv__(self, other):
        return Interval.enclose(other) / self


def log_near_one(x):
    # With u = (x-1)/(x+1), log(x) = 2 sum_{k>=0} u^(2k+1)/(2k+1).
    # For x in [1, 2], the omitted tail is bounded by a geometric series.
    u = (x - 1) / (x + 1)
    u_squared = u * u
    term = u
    result = Interval.enclose(0)
    for k in range(1000):
        result += 2 * term / (2 * k + 1)
        term *= u_squared
        tail = 2 * term / ((2 * k + 3) * (1 - u_squared))
        if tail.high < 1000:
            return result + Interval(0, tail.high)
    raise ArithmeticError("Logarithm series did not converge")


LOG_TWO = log_near_one(Interval.enclose(2))


def log_point(tick):
    if tick <= 0:
        raise ValueError("Logarithm requires a positive argument")
    x = Interval(tick, tick)
    power = 0
    while x.low >= 2 * SCALE:
        x /= 2
        power += 1
    while x.low < SCALE:
        x *= 2
        power -= 1
    return log_near_one(x) + power * LOG_TWO


def log(x):
    x = Interval.enclose(x)
    low = log_point(x.low)
    if x.low == x.high:
        return low
    return Interval(low.low, log_point(x.high).high)


def exp_nonnegative(x):
    # Reduce to [0, 1], enclose the Taylor series, then square back.
    reductions = 0
    while x.high > SCALE:
        x /= 2
        reductions += 1
    term = result = Interval.enclose(1)
    for k in range(1, 500):
        term = term * x / k
        result += term
        tail = (term * x / (k + 1)) / (1 - x / (k + 2))
        if tail.high < 1000:
            result += Interval(0, tail.high)
            break
    else:
        raise ArithmeticError("Exponential series did not converge")
    for _ in range(reductions):
        result *= result
    return result


# A failure probability exp(-exponent) must be at most 10^-4.
MIN_EXPONENT = log(10**4)
PROBABILITY_RESOLUTION_EXPONENT = log(PROBABILITY_SCALE)


def fixed_decimal(ticks, places):
    whole, fraction = divmod(ticks, 10**places)
    return f"{whole}.{fraction:0{places}d}"


def success_probability_lower(exponent):
    if exponent.low >= PROBABILITY_RESOLUTION_EXPONENT.high:
        failure_ticks = 1
    else:
        failure = 1 / exp_nonnegative(exponent)
        failure_ticks = ceil_div(failure.high * PROBABILITY_SCALE, SCALE)
    return fixed_decimal(PROBABILITY_SCALE - failure_ticks, PROBABILITY_PLACES)


def theorem_one_floor(basis_count):
    power = exp_nonnegative(3 * log(basis_count - 4) / 5)
    floor = 1 / (4 * exp_nonnegative(17 / power))
    ticks = floor.low * FLOOR_SCALE // SCALE
    if floor.high * FLOOR_SCALE >= (ticks + 1) * SCALE:
        raise ArithmeticError("Theorem 1 floor rounding is unresolved")
    return ticks


def near_half_exponent(dimension, basis_count, floor_ticks):
    # Test c = 1/2 - epsilon on the same 18-place grid used in the CSV.
    epsilon_tick = (HALF_FLOOR - floor_ticks) * (SCALE // FLOOR_SCALE)
    epsilon = Interval(epsilon_tick, epsilon_tick)
    squared_epsilon = epsilon * epsilon
    required = 8 * (1 + log(1 / epsilon)) / squared_epsilon
    exponent = (basis_count * (dimension + 16)) * squared_epsilon / 16
    available = basis_count * SCALE
    if required.high <= available and exponent.low >= MIN_EXPONENT.high:
        return exponent
    if required.low > available or exponent.high < MIN_EXPONENT.low:
        return None
    raise ArithmeticError("Theorem 3 feasibility is unresolved")


def theorem_three_floor(dimension, basis_count):
    # Both constraints hold for an initial segment of the positive floor grid.
    lower, upper = 1, HALF_FLOOR
    exponent = near_half_exponent(dimension, basis_count, lower)
    if exponent is None:
        return None
    while upper - lower > 1:
        middle = (lower + upper) // 2
        trial = near_half_exponent(dimension, basis_count, middle)
        if trial is None:
            upper = middle
        else:
            lower, exponent = middle, trial
    return lower, 3, exponent


def bound_row(dimension):
    basis_count = dimension + 1
    candidates = []
    if basis_count >= 5:
        candidates.append((theorem_one_floor(basis_count), 1, Interval.enclose(dimension + 8)))
    if basis_count >= 55:
        candidates.append((FLOOR_SCALE // 10, 2, Interval.enclose(basis_count * (dimension + 10)) / 45))
    if basis_count >= 195:
        candidates.append((FLOOR_SCALE // 4, 2, Interval.enclose(basis_count * (dimension + 10)) / 190))
    near_half = theorem_three_floor(dimension, basis_count)
    if near_half is not None:
        candidates.append(near_half)
    eligible = [row for row in candidates if row[2].low >= MIN_EXPONENT.high]
    if not eligible:
        return dimension, basis_count, "", "", ""
    ticks, theorem, exponent = max(eligible, key=lambda row: row[0])
    floor = fixed_decimal(ticks, FLOOR_PLACES)
    if theorem == 2:
        floor = floor.rstrip("0")
    return dimension, basis_count, floor, theorem, success_probability_lower(exponent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", nargs="+", type=int,
                        help="dimensions to evaluate (default: dimensions from the companion CSV)")
    parser.add_argument("--output", type=Path, help="new CSV path (default: standard output)")
    args = parser.parse_args()
    dimensions = args.dimensions
    if dimensions is None:
        with TABLE.open(encoding="utf-8", newline="") as stream:
            dimensions = [int(row["d"]) for row in csv.DictReader(stream)]
    if not dimensions or min(dimensions) < 2 or len(dimensions) != len(set(dimensions)):
        parser.error("dimensions must be distinct integers of at least 2")
    if args.output is not None and args.output.exists():
        parser.error("--output must designate a new file")
    rows = [bound_row(dimension) for dimension in dimensions]
    if args.output is None:
        write_table(sys.stdout, rows)
    else:
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            write_table(stream, rows)


def write_table(stream, rows):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(rows)


if __name__ == "__main__":
    main()
