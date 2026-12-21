#include "scope_exit.hpp"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <type_traits>

void require(bool condition)
{
    if (!condition) throw std::runtime_error("Scope exit check failed");
}

int main()
{
    try {
        int calls = 0;
        {
            scope_exit guard([&] { ++calls; });
            static_assert(!std::is_copy_constructible_v<decltype(guard)>);
            static_assert(!std::is_move_constructible_v<decltype(guard)>);
            require(calls == 0);
        }
        require(calls == 1);
        try {
            scope_exit guard([&] { ++calls; });
            throw std::runtime_error("Exercise stack unwinding");
        } catch (const std::runtime_error&) {}
        require(calls == 2);

        const auto earlyReturn = [&] {
            scope_exit guard([&] { ++calls; });
            return 42;
        };
        require(earlyReturn() == 42 && calls == 3);
        {
            scope_exit guard([value = std::make_unique<int>(4), &calls] {
                calls += *value;
            });
        }
        require(calls == 7);
        std::cout << "Scope exit tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
