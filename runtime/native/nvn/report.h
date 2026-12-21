#pragma once
// A problem report in one press (report.cpp): the zip's path, or empty with *error set.
#include <string>
namespace nvn::report {
std::string Make(std::string* error);
}
