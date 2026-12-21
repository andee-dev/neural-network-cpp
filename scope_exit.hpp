#pragma once

#include <type_traits>
#include <utility>

// Runs cleanup once when leaving the scope, including during exception unwinding.
// The cleanup function must not throw. Keep the guard in a named local variable.
template<class Function>
class scope_exit
{
    static_assert(std::is_nothrow_move_constructible_v<Function>,
                  "Cleanup must be nothrow move constructible");
    static_assert(std::is_invocable_v<Function&>, "Cleanup must be callable");

public:
    explicit scope_exit(Function cleanup) noexcept
        : cleanup_(std::move(cleanup)) {}

    scope_exit(const scope_exit&) = delete;
    scope_exit& operator=(const scope_exit&) = delete;
    scope_exit(scope_exit&&) = delete;
    scope_exit& operator=(scope_exit&&) = delete;

    ~scope_exit() noexcept { cleanup_(); }

private:
    Function cleanup_;
};
