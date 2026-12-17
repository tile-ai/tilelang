/*!
 * \file backend/common/codegen/codegen_c_base.h
 * \brief Self-hosted CodeGenC and CodeGenTileLangCBase for TileLang's C-like
 *        code generators (zero dependency on private tvm-tirx/src/* headers).
 */
#ifndef TILELANG_BACKEND_COMMON_CODEGEN_CODEGEN_C_BASE_H_
#define TILELANG_BACKEND_COMMON_CODEGEN_CODEGEN_C_BASE_H_

#include <tvm/codegen/codegen.h>
#include <tvm/ir/expr_functor.h>
#include <tvm/ir/function.h>
#include <tvm/ir/location.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/attr.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>

#include <sstream>
#include <streambuf>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "backend/common/codegen/codegen_source_base.h"
#include "op/tl_ops.h"
#include "support/tl_export.h"

namespace tvm {
namespace tl {
namespace codegen {

using namespace tirx;

/*!
 * \brief Self-hosted C-family code generator base class.
 */
class TL_DLL CodeGenC
    : public tvm::ExprFunctor<void(const Expr &, std::ostream &)>,
      public StmtFunctor<void(const Stmt &)>,
      public CodeGenSourceBase {
public:
  using tvm::ExprFunctor<void(const Expr &, std::ostream &)>::Dispatch;
  using tvm::ExprFunctor<void(const Expr &, std::ostream &)>::Dispatch_;
  using StmtFunctor::Dispatch;
  using StmtFunctor::Dispatch_;

  void Init(bool output_ssa);

  virtual void DeclareFunction(const GlobalVar &gvar, const Function &func);
  virtual void AddFunction(const GlobalVar &gvar, const Function &func);
  ffi::String GetFunctionName(const GlobalVar &gvar);
  virtual std::string Finish();

  void PrintStmt(const Stmt &n) { Dispatch(n); }
  void PrintExpr(const PrimExpr &n, std::ostream &os);
  void PrintExpr(const Expr &n, std::ostream &os);
  std::string PrintExpr(const PrimExpr &n) {
    std::ostringstream os;
    PrintExpr(n, os);
    return os.str();
  }
  std::string PrintExpr(const Expr &n) {
    std::ostringstream os;
    PrintExpr(n, os);
    return os.str();
  }

  virtual void PrintFunctionSignature(const ffi::String &function_name,
                                      const Function &func, std::ostream &os);
  virtual void PrintFuncPrefix(std::ostream &os);
  virtual void PrintExtraAttrs(const Function &f, std::ostream &os);
  virtual void PreFunctionBody(const Function &f) {}
  virtual void InitFuncState(const Function &f);

  bool RegisterFunctionName(const GlobalVar &gvar, const Function &func);
  virtual void PrintFunctionParameters(const Function &func, std::ostream &os);

  // Expression visitors
  void Dispatch_(const VarObj *op, std::ostream &os) override;
  void Dispatch_(const TensorLoadObj *op, std::ostream &os) override;
  void Dispatch_(const prim::LetObj *op, std::ostream &os) override;
  void Dispatch_(const CallObj *op, std::ostream &os) override;
  void Dispatch_(const prim::AddObj *op, std::ostream &os) override;
  void Dispatch_(const prim::SubObj *op, std::ostream &os) override;
  void Dispatch_(const prim::MulObj *op, std::ostream &os) override;
  void Dispatch_(const prim::DivObj *op, std::ostream &os) override;
  void Dispatch_(const prim::ModObj *op, std::ostream &os) override;
  void Dispatch_(const prim::MinObj *op, std::ostream &os) override;
  void Dispatch_(const prim::MaxObj *op, std::ostream &os) override;
  void Dispatch_(const prim::EQObj *op, std::ostream &os) override;
  void Dispatch_(const prim::NEObj *op, std::ostream &os) override;
  void Dispatch_(const prim::LTObj *op, std::ostream &os) override;
  void Dispatch_(const prim::LEObj *op, std::ostream &os) override;
  void Dispatch_(const prim::GTObj *op, std::ostream &os) override;
  void Dispatch_(const prim::GEObj *op, std::ostream &os) override;
  void Dispatch_(const prim::AndObj *op, std::ostream &os) override;
  void Dispatch_(const prim::OrObj *op, std::ostream &os) override;
  void Dispatch_(const prim::CastObj *op, std::ostream &os) override;
  void Dispatch_(const prim::NotObj *op, std::ostream &os) override;
  void Dispatch_(const prim::LShiftObj *op, std::ostream &os) override;
  void Dispatch_(const prim::RShiftObj *op, std::ostream &os) override;
  void Dispatch_(const prim::BitwiseAndObj *op, std::ostream &os) override;
  void Dispatch_(const prim::BitwiseOrObj *op, std::ostream &os) override;
  void Dispatch_(const prim::BitwiseXorObj *op, std::ostream &os) override;
  void Dispatch_(const prim::BitwiseNotObj *op, std::ostream &os) override;
  void Dispatch_(const prim::SelectObj *op, std::ostream &os) override;
  void Dispatch_(const prim::RampObj *op, std::ostream &os) override;
  void Dispatch_(const prim::ShuffleObj *op, std::ostream &os) override;
  void Dispatch_(const prim::BroadcastObj *op, std::ostream &os) override;
  void Dispatch_(const IntImmObj *op, std::ostream &os) override;
  void Dispatch_(const FloatImmObj *op, std::ostream &os) override;
  void Dispatch_(const StringImmObj *op, std::ostream &os) override;

  // Statement visitors
  void Dispatch_(const BindObj *op) override;
  void Dispatch_(const TensorStoreObj *op) override;
  void Dispatch_(const ForObj *op) override;
  void Dispatch_(const WhileObj *op) override;
  void Dispatch_(const ReturnObj *op) override;
  void Dispatch_(const BreakObj *op) override;
  void Dispatch_(const ContinueObj *op) override;
  void Dispatch_(const IfObj *op) override;
  void DispatchAllocTensor(const BindObj *op, const CallObj *buffer_call);
  void Dispatch_(const RegionStmtObj *op) override;
  void Dispatch_(const AssertStmtObj *op) override;
  void Dispatch_(const EvaluateObj *op) override;
  void Dispatch_(const SeqStmtObj *op) override;
  void DispatchDeclTensor(const BindObj *op, const CallObj *buffer_call);

  virtual void BindThreadIndex(const PrimVar &var,
                               const ffi::String &thread_tag);
  void PrintStorageQualifier(const VarObj *var, std::ostream &os);
  virtual void PrintStorageScope(const runtime::MemoryScope &scope,
                                 std::ostream &os);
  virtual void PrintStorageSync(const CallObj *op);
  virtual void PrintVecBinaryOp(const std::string &op, const PrimType &op_type,
                                PrimExpr lhs, PrimExpr rhs, std::ostream &os);
  virtual std::string GetVecLoad(const PrimType &t, const VarObj *buffer,
                                 PrimExpr base);
  virtual void PrintVecStore(const VarObj *buffer, const PrimType &t,
                             PrimExpr base, const std::string &value);
  virtual void PrintVecElemLoad(const std::string &vec, const PrimType &t,
                                int i, std::ostream &os);
  virtual void PrintVecElemStore(const std::string &vec, const PrimType &t,
                                 int i, const std::string &value);
  virtual void PrintVecConstructor(const PrimType &t, std::ostream &os);
  virtual std::string CastFromTo(std::string value, const PrimType &from,
                                 const PrimType &target);
  virtual void PrintVecElemLoadExpr(const PrimType &t, int i,
                                    const std::string &value, std::ostream &os);
  virtual void PrintRestrict(const Var &v, std::ostream &os);

protected:
  std::string PrintExprToSSA(const Expr &expr);
  void PrintEscapedCString(const std::string &str, std::ostream &os);
  std::string GetStructRef(const Type &t, const Expr &buffer,
                           const PrimExpr &index, int kind);
  virtual std::string GetBufferRef(const PrimType &t, const VarObj *buffer,
                                   PrimExpr index);

  virtual void HandleVolatileLoads(const std::string &value,
                                   const TensorLoadObj *op, std::ostream &os) {
    os << value;
  }
  virtual bool IsScopePartOfType() const { return true; }
  virtual void
  GenerateForwardFunctionDeclarations(ffi::String global_symbol,
                                      const ffi::Array<Type> &arg_types,
                                      const Type &ret_type) {}
  virtual void PrintCallExtern(Type ret_type, ffi::String global_symbol,
                               const ffi::Array<Expr> &args,
                               bool skip_first_arg, std::ostream &os);

  bool HandleTypeMatch(const VarObj *buf_var, const PrimType &t) const;
  void RegisterHandleType(const VarObj *buf_var, const PrimType &t);
  void RegisterHandleTypeFromPointer(const tvm::Var &var, const Expr *value);
  void PrintSSAAssign(const std::string &target, const std::string &src,
                      const Type &t) override;
  virtual void ReserveKeywordsAsUnique();

  virtual bool SupportsVolatileType(const Type &t) const {
    (void)t;
    return true;
  }

  bool IsVolatile(const VarObj *buf_var) const {
    return volatile_buf_.count(buf_var) != 0;
  }
  void MarkVolatile(const VarObj *buf_var) { volatile_buf_.insert(buf_var); }

  std::string restrict_keyword_{""};
  std::unordered_map<std::string, PrimExpr> thread_extents_;
  std::unordered_map<const VarObj *, PrimType> handle_data_type_;
  std::unordered_set<const VarObj *> pointer_offset_vars_;
  decltype(Op::GetAttrMap(
      tvm::tirx::op_attr::kGlobalSymbol)) op_attr_global_symbol_ =
      Op::GetAttrMap(tvm::tirx::op_attr::kGlobalSymbol);
  const Op &builtin_call_extern_ = tirx::call_extern_op();
  const Op &builtin_call_pure_extern_ = tirx::call_pure_extern_op();
  bool print_ssa_form_{false};
  bool has_tvm_ffi_main_func_{false};
  UniqueNameSupply func_name_supply_;

private:
  std::unordered_set<const VarObj *> volatile_buf_;
  prim::ExprDeepEqual deep_equal_;
  std::unordered_map<Var, const prim::LetObj *> let_binding_;
  std::unordered_map<GlobalVar, ffi::String> internal_functions_;
};

/*!
 * \brief Shared source assembly and optional #line directives for TileLang's
 *        C-like code generators (uses tvm::Location / SourceLocObj).
 */
class TL_DLL CodeGenTileLangCBase : public CodeGenC {
public:
  static constexpr int kStatementLevel = 1;
  static constexpr int kPerLineLevel = 2;

  void SetEmitLineDirectives(int level) {
    line_directive_level_ = level;
    if (line_directive_level_ >= kPerLineLevel) {
      line_anchoring_buf_.Install(&stream, this);
    } else {
      line_anchoring_buf_.Restore();
    }
  }

  void InitFuncState(const Function &f) override {
    CodeGenC::InitFuncState(f);
    if (line_directive_level_ < kPerLineLevel) {
      return;
    }
    enclosing_loc_ = UnknownLoc();
    function_loc_ = f->loc;
    last_loc_ = function_loc_;
    in_function_ = true;
  }

  void Dispatch(const Stmt &n) final {
    Location saved_enclosing = enclosing_loc_;
    if (line_directive_level_ >= kPerLineLevel) {
      if (ExtractSourceLoc_(n->loc) != nullptr) {
        enclosing_loc_ = n->loc;
        last_loc_ = n->loc;
      } else if (!n.as<SeqStmtObj>() &&
                 ExtractSourceLoc_(enclosing_loc_) == nullptr &&
                 ExtractSourceLoc_(function_loc_) != nullptr) {
        enclosing_loc_ =
            ExtractSourceLoc_(last_loc_) != nullptr ? last_loc_ : function_loc_;
      }
    } else if (line_directive_level_ >= kStatementLevel &&
               ExtractSourceLoc_(n->loc) != nullptr) {
      EmitLocDirective_(n->loc);
    }
    DispatchStmtImpl_(n);
    enclosing_loc_ = saved_enclosing;
  }

  void PreFunctionBody(const Function &f) override {
    if (line_directive_level_ == kStatementLevel &&
        ExtractSourceLoc_(f->loc) != nullptr) {
      EmitLocDirective_(f->loc);
    }
  }

  std::string Finish() final {
    line_anchoring_buf_.Restore();
    std::ostringstream code;
    code << preamble_stream_.str();
    EmitPreamble_(code);
    code << import_c_stream_.str();
    code << CodeGenC::Finish();
    return code.str();
  }

protected:
  virtual void EmitPreamble_(std::ostream &) const {}
  bool HasImportedC() const { return has_imported_c_; }

  void BeginRawSource() {
    if (line_directive_level_ >= kPerLineLevel) {
      line_anchoring_buf_.BeginRawSource();
    }
  }

  void EndRawSource() {
    if (line_directive_level_ >= kPerLineLevel) {
      line_anchoring_buf_.EndRawSource();
    }
  }

  std::ostringstream preamble_stream_;

private:
  static constexpr const char *kGeneratedSourceDirective =
      "#line 1 \"<tilelang-generated>\"\n";

  static const SourceLocObj *ExtractSourceLoc_(const Location &loc) {
    if (const auto *sl = loc.as<SourceLocObj>())
      return sl;
    if (const auto *cs = loc.as<CallSiteLocObj>())
      return ExtractSourceLoc_(cs->callee);
    return nullptr;
  }

  void DispatchStmtImpl_(const Stmt &n) {
    if (const auto *region = n.as<RegionStmtObj>()) {
      if (region->op.same_as(tl::region_op::code_block())) {
        if (auto src_val = region->attrs->dict.Get("pragma_import_c")) {
          auto src = src_val.value().cast<ffi::String>();
          has_imported_c_ = has_imported_c_ || !src.empty();
          import_c_stream_ << src << "\n\n";
          PrintStmt(region->body);
          return;
        }
      }
    }
    CodeGenC::Dispatch(n);
  }

  std::string NextLineDirective_() const {
    const Location anchor = ExtractSourceLoc_(enclosing_loc_) != nullptr
                                ? enclosing_loc_
                                : function_loc_;
    if (ExtractSourceLoc_(anchor) != nullptr) {
      return FormatLocDirective_(anchor);
    }
    return in_function_ ? kGeneratedSourceDirective : std::string();
  }

  std::string FormatLocDirective_(const Location &loc) const {
    const SourceLocObj *sl = ExtractSourceLoc_(loc);
    if (sl == nullptr || sl->start_line <= 0) {
      return std::string();
    }
    std::string directive = "#line " + std::to_string(sl->start_line) + " \"";
    for (char c : static_cast<std::string>(sl->source_name->name)) {
      if (c == '\\' || c == '"')
        directive += '\\';
      directive += c;
    }
    return directive + "\"\n";
  }

  void EmitLocDirective_(const Location &loc) {
    const std::string directive = FormatLocDirective_(loc);
    if (directive.empty())
      return;
    if (directive == last_directive_ && stream.tellp() == last_directive_pos_)
      return;
    stream << directive;
    last_directive_ = directive;
    last_directive_pos_ = stream.tellp();
  }

  class LineAnchoringBuf final : public std::streambuf {
  public:
    void Install(std::ostream *stream, CodeGenTileLangCBase *owner) {
      if (stream_ != nullptr)
        return;
      stream_ = stream;
      owner_ = owner;
      target_ = stream->rdbuf();
      stream->rdbuf(this);
    }
    void Restore() {
      if (stream_ == nullptr)
        return;
      FlushIndent_();
      stream_->rdbuf(target_);
      stream_ = nullptr;
    }
    ~LineAnchoringBuf() override { Restore(); }
    void BeginRawSource() {
      if (suspended_)
        return;
      FlushIndent_();
      WriteRaw_(owner_->NextLineDirective_());
      at_line_start_ = true;
      suspended_ = true;
    }
    void EndRawSource() { suspended_ = false; }

  protected:
    std::streamsize xsputn(const char *data, std::streamsize size) override {
      if (suspended_) {
        WriteRaw_(data, size);
        if (size > 0)
          at_line_start_ = data[size - 1] == '\n';
        return size;
      }
      for (std::streamsize i = 0; i < size; ++i)
        Put_(data[i]);
      return size;
    }
    int_type overflow(int_type ch) override {
      if (traits_type::eq_int_type(ch, traits_type::eof()))
        return traits_type::not_eof(ch);
      const char c = traits_type::to_char_type(ch);
      if (suspended_) {
        WriteRaw_(&c, 1);
        at_line_start_ = c == '\n';
        return ch;
      }
      Put_(c);
      return ch;
    }
    int sync() override { return target_ == nullptr ? 0 : target_->pubsync(); }

  private:
    void Put_(char c) {
      if (!at_line_start_) {
        WriteRaw_(&c, 1);
        at_line_start_ = c == '\n';
        return;
      }
      if (c == ' ' || c == '\t') {
        indent_.push_back(c);
        return;
      }
      if (c == '\n') {
        FlushIndent_();
        WriteRaw_("\n", 1);
        return;
      }
      WriteRaw_(owner_->NextLineDirective_());
      FlushIndent_();
      WriteRaw_(&c, 1);
      at_line_start_ = false;
    }
    void FlushIndent_() {
      if (!indent_.empty()) {
        WriteRaw_(indent_);
        indent_.clear();
      }
    }
    void WriteRaw_(const char *data, std::streamsize size) {
      if (target_ != nullptr && size > 0)
        target_->sputn(data, size);
    }
    void WriteRaw_(const std::string &text) {
      WriteRaw_(text.data(), static_cast<std::streamsize>(text.size()));
    }

    std::ostream *stream_{nullptr};
    std::streambuf *target_{nullptr};
    CodeGenTileLangCBase *owner_{nullptr};
    bool at_line_start_{true};
    bool suspended_{false};
    std::string indent_;
  };

  int line_directive_level_{0};
  Location enclosing_loc_ = UnknownLoc();
  Location function_loc_ = UnknownLoc();
  Location last_loc_ = UnknownLoc();
  bool in_function_{false};
  LineAnchoringBuf line_anchoring_buf_;
  std::string last_directive_;
  std::streampos last_directive_pos_{};
  std::ostringstream import_c_stream_;
  bool has_imported_c_{false};
};

} // namespace codegen
} // namespace tl
} // namespace tvm

#endif // TILELANG_BACKEND_COMMON_CODEGEN_CODEGEN_C_BASE_H_
