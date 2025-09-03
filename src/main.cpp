#include <algorithm>
#include <cctype>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <boost/multiprecision/cpp_int.hpp>
#include <nlohmann/json.hpp>

using json = nlohmann::json;
using boost::multiprecision::cpp_int;

// --------- Parsing helpers ---------
static int digitValue(char c) {
    if (std::isdigit(static_cast<unsigned char>(c))) return c - '0';
    if (std::isalpha(static_cast<unsigned char>(c))) return std::tolower(c) - 'a' + 10;
    return -1;
}

// Convert string in base [2..36] to cpp_int (supports leading '-' and mixed case)
static cpp_int fromBase(const std::string& s, int base) {
    if (base < 2 || base > 36) throw std::invalid_argument("Base must be in [2..36].");
    std::string t;
    for (char c : s) {
        if (!std::isspace(static_cast<unsigned char>(c))) t.push_back(c);
    }
    if (t.empty()) throw std::invalid_argument("Empty value string.");

    bool neg = false;
    size_t i = 0;
    if (t[0] == '-') { neg = true; i = 1; }
    if (i >= t.size()) throw std::invalid_argument("Value is just '-'.");

    cpp_int val = 0;
    for (; i < t.size(); ++i) {
        char c = t[i];
        int dv = digitValue(c);
        if (dv < 0 || dv >= base) {
            std::ostringstream oss;
            oss << "Invalid digit '" << c << "' for base " << base;
            throw std::invalid_argument(oss.str());
        }
        val = val * base + dv;
    }
    return neg ? -val : val;
}

// --------- Polynomial helpers ---------
// Multiply a monic polynomial poly by (x - root).
// poly is highest-degree first: [a0, a1, ..., an]
static std::vector<cpp_int> multiplyByRoot(const std::vector<cpp_int>& poly, const cpp_int& root) {
    if (poly.empty()) return { cpp_int(1), -root }; // shouldn't happen for our flow
    const size_t n = poly.size();
    std::vector<cpp_int> out(n + 1);

    out[0] = poly[0]; // leading coef stays 1 for monic
    for (size_t i = 1; i < n; ++i) {
        // new[i] = a_i - root * a_{i-1}
        out[i] = poly[i] - root * poly[i - 1];
    }
    // new[n] = -root * a_{n-1}
    out[n] = -root * poly[n - 1];
    return out;
}

static std::vector<cpp_int> buildMonicFromRoots(const std::vector<cpp_int>& roots) {
    std::vector<cpp_int> coefs{ cpp_int(1) }; // P(x) = 1
    for (const auto& r : roots) {
        coefs = multiplyByRoot(coefs, r);
    }
    return coefs; // highest-degree first
}

static std::string coeffToString(const cpp_int& x) {
    std::ostringstream oss;
    oss << x;
    return oss.str();
}

static std::string humanPolynomial(const std::vector<cpp_int>& c) {
    // c[0] x^m + c[1] x^(m-1) + ... + c[m]
    std::ostringstream oss;
    const size_t m = c.size() ? c.size() - 1 : 0;
    bool firstTerm = true;
    for (size_t i = 0; i < c.size(); ++i) {
        cpp_int coef = c[i];
        int power = static_cast<int>(m - i);

        if (coef == 0) continue;

        // Sign
        if (firstTerm) {
            if (coef < 0) oss << "-";
        } else {
            oss << (coef < 0 ? " - " : " + ");
        }

        cpp_int abscoef = coef < 0 ? -coef : coef;

        // Coefficient
        bool printedCoef = false;
        if (!(abscoef == 1 && power > 0)) {
            oss << abscoef;
            printedCoef = true;
        }

        // Variable/power
        if (power > 1) {
            if (printedCoef) oss << "*";
            oss << "x^" << power;
        } else if (power == 1) {
            if (printedCoef) oss << "*";
            oss << "x";
        } else {
            // power == 0, already printed coef if any
        }

        firstTerm = false;
    }

    if (firstTerm) return "0"; // all coefficients were zero
    return oss.str();
}

// --------- Selection helpers ---------
static std::vector<size_t> parseIndices(const std::string& csv) {
    std::vector<size_t> idx;
    std::stringstream ss(csv);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) continue;
        size_t v = static_cast<size_t>(std::stoull(token));
        idx.push_back(v);
    }
    return idx;
}

static void printUsage() {
    std::cout <<
R"(Usage:
  polynomial_from_roots --input <path/to/input.json> [options]

Options:
  --output <path>           Write coefficients as JSON (strings) to file.
  --print-human             Also print P(x) in human-readable form.
  --select smallest         (default) use the smallest (k-1) roots (by value).
  --select first            use the first (k-1) roots in file order.
  --select random           pick (k-1) roots uniformly at random.
  --seed <int>              seed for --select random (default: nondeterministic).
  --indices a,b,c,...       0-based indices into the sorted roots to pick exactly (k-1) of them.

Notes:
  • Coefficients are printed highest-degree first (monic).
  • Supports bases 2..36, large integers (Boost.Multiprecision).
  • If k == 1, outputs constant polynomial '1'.
)";
}

// --------- Main ---------
int main(int argc, char* argv[]) {
    try {
        // --- CLI parse ---
        std::string inputPath;
        std::string outputPath;
        bool printHuman = false;
        std::string select = "smallest"; // smallest|first|random
        std::optional<unsigned> seed;
        std::optional<std::vector<size_t>> chosenIndices;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if ((arg == "--input" || arg == "-i") && i + 1 < argc) {
                inputPath = argv[++i];
            } else if (arg == "--output" && i + 1 < argc) {
                outputPath = argv[++i];
            } else if (arg == "--print-human") {
                printHuman = true;
            } else if (arg == "--select" && i + 1 < argc) {
                select = argv[++i];
            } else if (arg == "--seed" && i + 1 < argc) {
                seed = static_cast<unsigned>(std::stoul(argv[++i]));
            } else if (arg == "--indices" && i + 1 < argc) {
                chosenIndices = parseIndices(argv[++i]);
            } else if (arg == "--help" || arg == "-h") {
                printUsage();
                return 0;
            } else {
                std::cerr << "Unknown or incomplete option: " << arg << "\n";
                printUsage();
                return 2;
            }
        }

        if (inputPath.empty()) {
            std::cerr << "Missing --input <file>\n";
            printUsage();
            return 2;
        }

        // --- Read JSON ---
        std::ifstream in(inputPath);
        if (!in) throw std::runtime_error("Cannot open input file: " + inputPath);

        json j;
        in >> j;

        if (!j.contains("keys") || !j["keys"].contains("n") || !j["keys"].contains("k")) {
            throw std::runtime_error("JSON must contain 'keys' with 'n' and 'k'.");
        }
        const int n = j["keys"]["n"].get<int>();
        const int k = j["keys"]["k"].get<int>();
        if (k < 1) throw std::runtime_error("k must be >= 1.");
        const int degree = k - 1;

        // Edge: m=0 => constant polynomial 1
        if (degree == 0) {
            std::vector<cpp_int> coefs{ cpp_int(1) };
            std::cout << "Selected Roots (Decimal): []\n\n";
            std::cout << "Polynomial Coefficients (highest-degree first):\n";
            for (size_t i = 0; i < coefs.size(); ++i) {
                std::cout << "x^" << (coefs.size() - 1 - i) << ": " << coeffToString(coefs[i]) << "\n";
            }
            if (printHuman) {
                std::cout << "\nP(x) = " << humanPolynomial(coefs) << "\n";
            }
            if (!outputPath.empty()) {
                json out = { {"coefficients", { coeffToString(coefs[0]) }} };
                std::ofstream os(outputPath);
                os << out.dump(2) << "\n";
            }
            return 0;
        }

        // --- Parse all roots ---
        struct Root { cpp_int value; int base; std::string raw; std::string key; };
        std::vector<Root> roots;
        roots.reserve(n);

        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "keys") continue;
            if (!it.value().is_object()) continue;

            const auto& obj = it.value();
            if (!obj.contains("base") || !obj.contains("value"))
                throw std::runtime_error("Each root must have 'base' and 'value'.");

            const int base = std::stoi(obj["base"].get<std::string>());
            const std::string valueStr = obj["value"].get<std::string>();
            cpp_int val = fromBase(valueStr, base);

            roots.push_back(Root{ val, base, valueStr, it.key() });
        }

        if (static_cast<int>(roots.size()) < degree)
            throw std::runtime_error("Not enough roots provided: need at least " + std::to_string(degree));

        // --- Selection of (k-1) roots ---
        // Keep a copy in file order for --select first
        std::vector<Root> rootsFileOrder = roots;

        // Sort by numeric value for default behaviors and --indices
        std::sort(roots.begin(), roots.end(),
                  [](const Root& a, const Root& b){ return a.value < b.value; });

        std::vector<Root> chosen;
        chosen.reserve(degree);

        if (chosenIndices.has_value()) {
            const auto& idx = chosenIndices.value();
            if (idx.size() != static_cast<size_t>(degree))
                throw std::runtime_error("--indices must contain exactly (k-1) indices.");
            for (size_t id : idx) {
                if (id >= roots.size()) {
                    throw std::runtime_error("Index out of range in --indices: " + std::to_string(id));
                }
                chosen.push_back(roots[id]);
            }
        } else if (select == "smallest") {
            chosen.assign(roots.begin(), roots.begin() + degree);
        } else if (select == "first") {
            chosen.assign(rootsFileOrder.begin(), rootsFileOrder.begin() + degree);
        } else if (select == "random") {
            std::mt19937_64 rng(seed.has_value() ? *seed : std::random_device{}());
            std::vector<size_t> indices(roots.size());
            std::iota(indices.begin(), indices.end(), 0);
            std::shuffle(indices.begin(), indices.end(), rng);
            indices.resize(degree);
            for (size_t id : indices) chosen.push_back(roots[id]);
            // keep stable, just sort by value for consistent output (optional)
            std::sort(chosen.begin(), chosen.end(),
                      [](const Root& a, const Root& b){ return a.value < b.value; });
        } else {
            throw std::runtime_error("Unknown --select mode: " + select);
        }

        // --- Build polynomial ---
        std::vector<cpp_int> chosenValues;
        chosenValues.reserve(chosen.size());
        for (const auto& r : chosen) chosenValues.push_back(r.value);

        std::cout << "Selected Roots (Decimal): [";
        for (size_t i = 0; i < chosenValues.size(); ++i) {
            if (i) std::cout << ", ";
            std::cout << coeffToString(chosenValues[i]);
        }
        std::cout << "]\n\n";

        std::vector<cpp_int> coefficients = buildMonicFromRoots(chosenValues);

        std::cout << "Polynomial Coefficients (highest-degree first):\n";
        for (size_t i = 0; i < coefficients.size(); ++i) {
            std::cout << "x^" << (coefficients.size() - 1 - i) << ": "
                      << coeffToString(coefficients[i]) << "\n";
        }

        if (printHuman) {
            std::cout << "\nP(x) = " << humanPolynomial(coefficients) << "\n";
        }

        if (!outputPath.empty()) {
            json out;
            out["coefficients"] = json::array();
            for (const auto& c : coefficients) out["coefficients"].push_back(coeffToString(c));
            std::ofstream os(outputPath);
            os << out.dump(2) << "\n";
            std::cout << "\nWrote coefficients JSON to: " << outputPath << "\n";
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}