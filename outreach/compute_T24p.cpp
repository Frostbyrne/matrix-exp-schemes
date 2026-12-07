// 24+ kernel: 5 matmuls, matches exp Taylor series through degree 24 (certified).
// Source: https://github.com/Frostbyrne/matrix-exp-schemes (cert/m5d24_best.json)
// theta: double 2.5535, float 5.3225
template <typename scalar_t>
Tensor compute_T24p(const Tensor& A) {
  const scalar_t s_inv = 1.0 / 8.8300220750551883242;
  auto Y = A * s_inv;
  auto I = at::eye(A.size(-1), A.options()).expand_as(A);
  std::vector<Tensor> B = {I, Y, at::matmul(Y, Y)};
  { auto L = scalar_t(-0.00000051856859991068492363) * B[0] + scalar_t(0.0468065721568756887794) * B[1] + scalar_t(1.49606895697746405642) * B[2];
    auto R = scalar_t(-0.0862882279425759820571) * B[0] + scalar_t(-1.05197630649057553411) * B[1] + scalar_t(-0.791847022029926923756) * B[2];
    B.push_back(at::matmul(L, R)); }
  { auto L = scalar_t(0.000000074888513636107990129) * B[0] + scalar_t(1.41151268878447031435) * B[1] + scalar_t(-0.0295066434427789962799) * B[2] + scalar_t(-0.188517764487879677611) * B[3];
    auto R = scalar_t(-0.36690150776190637005) * B[0] + scalar_t(0.0589321869759639393707) * B[1] + scalar_t(-3.06813337452281580594) * B[2] + scalar_t(0.976530073737475393122) * B[3];
    B.push_back(at::matmul(L, R)); }
  { auto L = scalar_t(0.80895569756438008499) * B[0] + scalar_t(0.622204364311551446629) * B[1] + scalar_t(4.06921780906283778134) * B[2] + scalar_t(-0.85713650171286414198) * B[3] + scalar_t(-0.582514882787590694202) * B[4];
    auto R = scalar_t(-1.36340762844878572492) * B[0] + scalar_t(-7.3360943457153879943) * B[1] + scalar_t(-4.49400497760046926876) * B[2] + scalar_t(1.13412550161095995603) * B[3] + scalar_t(0.266088198110764072031) * B[4];
    B.push_back(at::matmul(L, R)); }
  { auto L = scalar_t(0.00849226077070339314643) * B[0] + scalar_t(1.10105563908257263971) * B[1] + scalar_t(-1.95048538021368129073) * B[2] + scalar_t(2.63394118891797666079) * B[3] + scalar_t(-2.43883382585170697958) * B[4] + scalar_t(-0.0170393890171228777401) * B[5];
    auto R = scalar_t(4.5665138529553286902) * B[0] + scalar_t(10.6432853370283666576) * B[1] + scalar_t(16.1590886671163858882) * B[2] + scalar_t(-2.32320184201342686359) * B[3] + scalar_t(-1.62241174412699753705) * B[4] + scalar_t(-0.357804310449076609148) * B[5];
    B.push_back(at::matmul(L, R)); }
  return scalar_t(0.00849226077070339314643) * B[0] + scalar_t(1.10105563908257263971) * B[1] + scalar_t(-1.95048538021368129073) * B[2] + scalar_t(2.63394118891797666079) * B[3] + scalar_t(-2.43883382585170697958) * B[4] + scalar_t(-0.0170393890171228777401) * B[5] + scalar_t(4.5665138529553286902) * B[6] + scalar_t(10.6432853370283666576) * B[7] + scalar_t(16.1590886671163858882) * B[8] + scalar_t(-2.32320184201342686359) * B[9] + scalar_t(-1.62241174412699753705) * B[10] + scalar_t(-0.357804310449076609148) * B[11] + scalar_t(0.0735890291571248934029) * B[12] + scalar_t(-15.4334009665845722865) * B[13] + scalar_t(-7.55864147024865298214) * B[14] + scalar_t(6.33344167020370788877) * B[15] + scalar_t(-0.0338864146318195141567) * B[16] + scalar_t(-0.651155330144601694796) * B[17] + scalar_t(1.53822487278344091136) * B[18];
}
