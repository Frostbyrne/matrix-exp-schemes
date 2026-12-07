// 24+ kernel: 5 matmuls; polynomial agrees with exp's Taylor series through degree 24 (certified).
// Source: https://github.com/Frostbyrne/matrix-exp-schemes  (cert/m5d24_sparse.json, 33 nonzero coefficients)
// theta (backward error <= u): double 2.5535, float 5.3225
template <typename scalar_t>
Tensor compute_T24p(const Tensor& A) {
  const auto Y = A * scalar_t(1.0 / 8.8300220750551883242);
  const auto I = at::eye(A.size(-1), A.options()).expand_as(A);
  std::vector<Tensor> B = {I, Y, at::matmul(Y, Y)};
  B.push_back(at::matmul(scalar_t(1.84385016752687343036) * B[1] + scalar_t(1.35597568538212008412) * B[2],
                          scalar_t(-0.670972809274589681845) * B[2]));
  B.push_back(at::matmul(scalar_t(1.29405348553557334659) * B[1] + scalar_t(0.00108940078521751197391) * B[2] + scalar_t(-0.226620070025661331899) * B[3],
                          scalar_t(-2.81093026448789267167) * B[2] + scalar_t(1.09721445278575131735) * B[3]));
  B.push_back(at::matmul(scalar_t(0.797529930032487407837) * B[1] + scalar_t(3.59227482878060326234) * B[2] + scalar_t(-1.00999315718107758756) * B[3] + scalar_t(-0.628721074950232200229) * B[4],
                          scalar_t(-7.21328786015712191825) * B[1] + scalar_t(-4.51013594226389252079) * B[2] + scalar_t(1.45012854325768795465) * B[3] + scalar_t(0.322152515121200846987) * B[4]));
  B.push_back(at::matmul(scalar_t(0.358692694953778159024) * I + scalar_t(2.18553728422133632529) * B[1] + scalar_t(-2.1552408791044229157) * B[2] + scalar_t(2.76545654265429518051) * B[3] + scalar_t(-2.7181689334069525753) * B[4] + scalar_t(-0.0181146221864032643411) * B[5],
                          scalar_t(13.8636462772452670832) * B[1] + scalar_t(19.4942673830231104508) * B[2] + scalar_t(-4.12279973575820844265) * B[3] + scalar_t(-2.44630481645632688992) * B[4] + scalar_t(-0.423872462528155144364) * B[5]));
  return scalar_t(1.0) * I + scalar_t(-32.7563136222482649701) * B[2] + scalar_t(32.7939883367442033814) * B[3] + scalar_t(-22.9404823994779571342) * B[4] + scalar_t(-0.69004529329102283332) * B[5] + scalar_t(1.77566808189353130182) * B[6];
}
