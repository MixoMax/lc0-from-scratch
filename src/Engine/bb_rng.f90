module bb_rng
    use iso_fortran_env, only: int32, int64, real64
    implicit none
    private

    public :: splitmix64, rotl64, rng_u64, rng_u01, rng_int, rng_normal, rng_gamma_03

contains

    ! Compiled with -fwrapv for defined 64-bit modular wraparound arithmetic.

    integer(int64) function splitmix64(state)
        integer(int64), intent(inout) :: state
        integer(int64) :: z
        state = state + ior(ishft(int(z'9E3779B9', int64), 32), int(z'7F4A7C15', int64))
        z = state
        z = ieor(z, ishft(z, -30)) * ior(ishft(int(z'BF58476D', int64), 32), int(z'1CE4E5B9', int64))
        z = ieor(z, ishft(z, -27)) * ior(ishft(int(z'94D049BB', int64), 32), int(z'133111EB', int64))
        splitmix64 = ieor(z, ishft(z, -31))
    end function splitmix64

    pure integer(int64) function rotl64(x, k)
        integer(int64), intent(in) :: x
        integer(int32), intent(in) :: k
        rotl64 = ior(ishft(x, k), ishft(x, k - 64))
    end function rotl64

    integer(int64) function rng_u64(s)
        integer(int64), intent(inout) :: s(4)
        integer(int64) :: res, t
        res = rotl64(s(2) * 5_int64, 7) * 9_int64
        t = ishft(s(2), 17)
        s(3) = ieor(s(3), s(1))
        s(4) = ieor(s(4), s(2))
        s(2) = ieor(s(2), s(3))
        s(1) = ieor(s(1), s(4))
        s(3) = ieor(s(3), t)
        s(4) = rotl64(s(4), 45)
        rng_u64 = res
    end function rng_u64

    real(real64) function rng_u01(s)
        integer(int64), intent(inout) :: s(4)
        integer(int64) :: u
        ! 53-bit uniform in (0, 1)
        u = ishft(rng_u64(s), -11)
        rng_u01 = (real(u, real64) + 0.5_real64) * 1.1102230246251565e-16_real64
    end function rng_u01

    integer(int32) function rng_int(s, n)
        integer(int64), intent(inout) :: s(4)
        integer(int32), intent(in) :: n
        integer(int64) :: r
        ! Upper 32 bits are high quality in xoshiro256**
        r = ishft(rng_u64(s), -32)
        rng_int = int(mod(r, int(n, int64)), int32)
    end function rng_int

    real(real64) function rng_normal(s)
        integer(int64), intent(inout) :: s(4)
        real(real64) :: u1, u2
        u1 = rng_u01(s)
        u2 = rng_u01(s)
        rng_normal = sqrt(-2.0_real64 * log(u1)) * cos(6.2831853071795864769_real64 * u2)
    end function rng_normal

    real(real64) function rng_gamma_03(s)
        integer(int64), intent(inout) :: s(4)
        ! Sample Gamma(0.3) via Gamma(1.3) * U^(1/0.3) using Marsaglia-Tsang
        real(real64), parameter :: d = 1.3_real64 - 1.0_real64 / 3.0_real64
        real(real64), parameter :: inv_alpha = 1.0_real64 / 0.3_real64
        real(real64) :: c, x, v, u, g13

        c = 1.0_real64 / sqrt(9.0_real64 * d)
        do
            do
                x = rng_normal(s)
                v = 1.0_real64 + c * x
                if (v > 0.0_real64) exit
            end do
            v = v * v * v
            u = rng_u01(s)
            if (u < 1.0_real64 - 0.0331_real64 * (x * x) * (x * x)) then
                g13 = d * v
                exit
            end if
            if (log(u) < 0.5_real64 * x * x + d * (1.0_real64 - v + log(v))) then
                g13 = d * v
                exit
            end if
        end do
        rng_gamma_03 = g13 * (rng_u01(s) ** inv_alpha)
    end function rng_gamma_03

end module bb_rng
