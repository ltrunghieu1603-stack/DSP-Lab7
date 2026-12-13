// =========================================================
// DSP - Lab 7 : Discrete Fourier Transform (Scilab)
// =========================================================
clear; clc;
d = get_absolute_file_path("lab7.sce");
funcprot(0);
if isfile(d + "output.txt") then deletefile(d + "output.txt"); end
diary(d + "output.txt");

// ---------- Exercise 1 : verify hand computation ----------
mprintf("===== Exercise 1 =====\n");
x1a = [20 5];       X1a = fft(x1a);
x1b = [3 2 5 1];    X1b = fft(x1b);
disp("X (2-point) =", X1a);
disp("X (4-point) =", X1b);

// ---------- Exercise 2 : conjugate symmetry ----------
mprintf("\n===== Exercise 2 =====\n");
N = 9;
X = zeros(1,N);
X(1) = 3.1;            // X(0)
X(3) = 2.5 + 4.6*%i;   // X(2)
X(5) = -1.7 + 5.2*%i;  // X(4)
X(7) = 9.3 + 6.3*%i;   // X(6)
X(9) = 5.5 - 8.0*%i;   // X(8)
for k = [1 3 5 7]
    X(k+1) = conj(X(N-k+1));   // X(k) = X*(N-k)
end
disp("Full X(k), k=0..8 =", X.');
x2 = ifft(X);
mprintf("max |imag(x(n))| = %g  (x(n) is real)\n", max(abs(imag(x2))));

// ---------- Exercise 3 : modulation property ----------
mprintf("\n===== Exercise 3 =====\n");
Xk = [5 6 1 2 9];
x3 = ifft(Xk);
n = 0:4;
W5 = exp(-%i*2*%pi/5);
g3 = (W5 .^ (-2*n)) .* x3;
G3 = fft(g3);
disp("G(k) = ", clean(G3));

// ---------- Exercise 4 : circular convolution ----------
mprintf("\n===== Exercise 4 =====\n");
g4 = [1 2 1 -1];
h4 = [0 1/3 -1/3 1/3];
y4 = clean(real(ifft(fft(g4).*fft(h4))));
disp("g (4) h = ", y4);

// ---------- Exercise 5 ----------
mprintf("\n===== Exercise 5 =====\n");
N = 20; n = 0:N-1;
x5 = sin(2*%pi*2*n/N);
X5 = clean(fft(x5), 1e-10);
for k = 0:N-1
    mprintf("X(%2d) = %8.4f %+8.4fj\n", k, real(X5(k+1)), imag(X5(k+1)));
end
f = scf(0); clf(f);
f.figure_size = [900 650];
subplot(3,1,1);
plot2d3(n, x5); plot(n, x5, "bo");
xtitle("Ex5: x(n) = sin(2*pi*2n/20)", "n", "x(n)"); xgrid();
subplot(3,1,2);
plot2d3(n, abs(X5)); plot(n, abs(X5), "ro");
xtitle("|X(k)|", "k", "|X(k)|"); xgrid();
subplot(3,1,3);
plot2d3(n, imag(X5)); plot(n, imag(X5), "mo");
xtitle("Im{X(k)}  (Re{X(k)} = 0)", "k", "Im X(k)"); xgrid();
xs2png(f, d + "ex5.png");

// ---------- Exercise 6 : circular convolution ----------
mprintf("\n===== Exercise 6 =====\n");
function y = cconv_fft(x, h)
    // circular convolution using the DFT
    if length(x) <> length(h) then error("Sequences must have equal length"); end
    y = ifft(fft(x) .* fft(h));
    if isreal(x) & isreal(h) then y = real(y); end
endfunction

function y = cconv_direct(x, h)
    // direct circular convolution: y(n) = sum_m x(m) h((n-m) mod N)
    N = length(x);
    if length(h) <> N then error("Sequences must have equal length"); end
    y = zeros(1, N);
    for n = 0:N-1
        for m = 0:N-1
            y(n+1) = y(n+1) + x(m+1) * h(pmodulo(n-m, N)+1);
        end
    end
endfunction

ya = cconv_fft(g4, h4);
yb = cconv_direct(g4, h4);
disp("Ex4 data - FFT method   :", clean(ya));
disp("Ex4 data - direct method:", clean(yb));
xr = rand(1,16); hr = rand(1,16);
y6a = cconv_fft(xr, hr); y6b = cconv_direct(xr, hr);
mprintf("Random N=16: max |y_fft - y_direct| = %g\n", max(abs(y6a - y6b)));

f = scf(1); clf(f); f.figure_size = [900 450];
plot2d3(0:15, y6b); plot(0:15, y6b, "bo"); plot(0:15, y6a, "r+");
legend(["","direct","FFT"]);
xtitle("Ex6: circular convolution of two random 16-point sequences", "n", "y(n)"); xgrid();
xs2png(f, d + "ex6.png");

// ---------- Exercise 7 : linear convolution via FFT ----------
mprintf("\n===== Exercise 7 =====\n");
function y = lconv_fft(x, h)
    // linear convolution using the DFT with zero-padding
    L = length(x) + length(h) - 1;
    Nf = 2^nextpow2(L);                // FFT length >= L (power of 2)
    X = fft([x(:).' zeros(1, Nf-length(x))]);
    H = fft([h(:).' zeros(1, Nf-length(h))]);
    y = ifft(X .* H);
    y = y(1:L);                        // keep the L valid samples
    if isreal(x) & isreal(h) then y = real(y); end
endfunction

x7 = [1 2 3 4 5];
h7 = [1 -1 2];
disp("lconv_fft =", clean(lconv_fft(x7, h7)));
disp("conv      =", conv(x7, h7));
xr = rand(1,37); hr = rand(1,20);
y7a = lconv_fft(xr, hr); y7b = conv(xr, hr);
mprintf("Random (37,20): length = %d, max |lconv_fft - conv| = %g\n", length(y7a), max(abs(y7a - y7b)));

f = scf(2); clf(f); f.figure_size = [900 450];
k = 0:length(y7b)-1;
plot2d3(k, y7b); plot(k, y7b, "bo"); plot(k, y7a, "r+");
legend(["","conv","lconv\_fft"]);
xtitle("Ex7: linear convolution (37-pt * 20-pt)", "n", "y(n)"); xgrid();
xs2png(f, d + "ex7.png");

// ---------- Exercise 8 ----------
mprintf("\n===== Exercise 8 =====\n");
x = rand(1,126); g = rand(1,126);
y1 = conv(x,g);
y2 = real(ifft(fft([x zeros(1,120)]) .* fft([g zeros(1,120)])));
y3 = real(ifft(fft([x zeros(1,125)]) .* fft([g zeros(1,125)])));
y4 = real(ifft(fft([x zeros(1,130)]) .* fft([g zeros(1,130)])));
mprintf("length(y1)=%d, length(y2)=%d, length(y3)=%d, length(y4)=%d\n", ..
        length(y1), length(y2), length(y3), length(y4));
mprintf("Method 2 : max|y2 - y1(1:246)|   = %g\n", max(abs(y2 - y1(1:246))));
mprintf("Method 3 : max|y3 - y1|          = %g\n", max(abs(y3 - y1)));
mprintf("Method 4 : max|y4(1:251) - y1|   = %g, max|y4(252:256)| = %g\n", ..
        max(abs(y4(1:251) - y1)), max(abs(y4(252:256))));
mprintf("Method 2 aliasing check: max|y2 - (y1(1:246)+[y1(247:251) zeros(1,241)])| = %g\n", ..
        max(abs(y2 - (y1(1:246) + [y1(247:251) zeros(1,241)]))));

f = scf(3); clf(f); f.figure_size = [900 650];
subplot(2,1,1);
plot(0:250, y1, "b-"); plot(0:245, y2, "r--");
legend(["Method 1 (conv)","Method 2 (N=246)"]);
xtitle("Ex8: Method 2 vs conv (error at first samples due to time aliasing)", "n", "y(n)"); xgrid();
subplot(2,1,2);
plot(0:250, y1, "b-"); plot(0:250, y3, "g--"); plot(0:255, y4, "m:");
legend(["Method 1","Method 3 (N=251)","Method 4 (N=256)"]);
xtitle("Ex8: Methods 1, 3, 4 coincide", "n", "y(n)"); xgrid();
xs2png(f, d + "ex8.png");

// operation counts (theoretical, complex multiplications)
mprintf("\nOperation count (multiplications):\n");
mprintf("Method 1 direct conv : %d real mults, %d real adds\n", 126*126, 125*125);
mprintf("Method 3 N=251 (prime, direct DFT) : 3*N^2 + N = %d complex mults\n", 3*251^2 + 251);
mprintf("Method 4 N=256 radix-2 FFT : 3*(N/2)log2(N) + N = %d complex mults\n", 3*128*8 + 256);

// timing
nrep = 2000;
tic(); for r=1:nrep, y = conv(x,g); end; t1 = toc();
tic(); for r=1:nrep, y = ifft(fft([x zeros(1,125)]).*fft([g zeros(1,125)])); end; t3 = toc();
tic(); for r=1:nrep, y = ifft(fft([x zeros(1,130)]).*fft([g zeros(1,130)])); end; t4 = toc();
mprintf("Timing (%d runs): M1 = %.4f s, M3 = %.4f s, M4 = %.4f s\n", nrep, t1, t3, t4);
diary(0);
