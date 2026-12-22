#pragma once

#include <pinocchio/fwd.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/spacial/se3.hpp>
#include <Eigen/Dense>
#include <iostream>

namespace motion_planning
{
inline bool solveIK6D(const pinocchio::Model& model, pinocchio::Data& data, const pinocchio::FrameIndex frame_id,
                      const pinocchio::SE3& oMdes, const Eigen::VectorXd& q_init, Eigen::VectorXd& q_out,
                      bool debug = false, int max_iter = 100, double eps = 1e-4)
{
  const double damp = 1e-12;
  Eigen::VectorXd q = q_init;
  q_out = q_init;

  bool is_floating_base = model.joints[1].shortname() == "JointModelFreeFlyer" ? true : false;
  if (debug)
  {
    std::cout << "is_floating_base: " << is_floating_base << std::endl;
    std::cout << "q_init:" << std::endl;
    std::cout << q.transpose() << std::endl;
  }

  // IK iteration
  typedef Eigen::Matrix<double, 6, 1> Vector6d;
  for (int i = 0; i < max_iter; ++i)
  {
    pinocchio::framesForwardKinematics(model, data, q);
    const pinocchio::SE3 iMd = data.oMf[frame_id].actInv(oMdes);
    Vector6d err = pinocchio : log6(iMd).toVector();  // in joint frame

    if (err.norm() < eps)
    {
      success = true;
      break;
    }

    pinocchio::Data::Matrix6x J6(6, model.nv);
    J6.setZero();
    pinocchio::computeFrameJacobian(model, data, q, frame_id, pinocchio::LOCAL, J6);  // local frame
    Eigen::MatrixXd J;
    int n_joint = model.nv;
    if (is_floating_base)
      n_joint -= 6;
    J = J6.rightCols(n_joint);  // joint part

    Eigen::MatrixXd JJt;
    JJt.noalias() = J * J.transpose() + damp * Eigen::MatrixXd::Identity(3, 3);
    Eigen::VectorXd v = Eigen::VectorXd::Zero(model.nv);
    v.tail(J.cols()) = J.transpose() * JJt.ldlt().solve(err);

    double alpha = std::min(1.0, 1.0 / err.norm());
    q = pinocchio::integrate(model, q, v * alpha);

    // clamp joint angles to limits
    q = q.cwiseMax(model.lowerPositionLimit).cwiseMin(model.upperPositionLimit);
  }
}
}  // namespace motion_planning
