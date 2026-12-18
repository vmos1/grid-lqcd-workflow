// Inline measurement QTOP_NAIVE_SPLIT: Chroma's QTOP_NAIVE (improved naive topological charge,
// lib/meas/inline/glue/inline_qnaive.cc) computed by qtop_naive_split() (qnaive_split.cc),
// which avoids nested shifts so that it runs on more than one rank under QDP-JIT.
//
// Same input and output as QTOP_NAIVE:
//   <elem><Name>QTOP_NAIVE_SPLIT</Name><Frequency>N</Frequency>
//     <Param><version>1</version><k5>0.05</k5></Param>
//     <NamedObject><gauge_id>default_gauge_field</gauge_id></NamedObject></elem>
// writes <QTop><update_no/><k5/><qtop/></QTop>.
//
// The measurement registers itself when the program loads (no change to the driver's
// registration list): link this object, and qnaive_split.o, into hmc or chroma.

#include <string>

#include "chromabase.h"
#include "io/xml_group_reader.h"
#include "meas/inline/abs_inline_measurement.h"
#include "meas/inline/abs_inline_measurement_factory.h"
#include "meas/inline/io/named_objmap.h"
#include "actions/gauge/gaugestates/gauge_createstate_factory.h"
#include "actions/gauge/gaugestates/gauge_createstate_aggregate.h"

namespace Chroma
{
  void qtop_naive_split(const multi1d<LatticeColorMatrix>& u, const Real k5, Double& qtop);

  namespace InlineQTopSplitEnv
  {
    struct Params
    {
      Params(XMLReader& xml_in, const std::string& path);

      unsigned long frequency;
      GroupXML_t cgs;
      Real k5;
      std::string gauge_id;
    };

    Params::Params(XMLReader& xml_in, const std::string& path)
    {
      try
      {
        XMLReader top(xml_in, path);

        if (top.count("Frequency") == 1)
          read(top, "Frequency", frequency);
        else
          frequency = 1;

        XMLReader param(top, "Param");
        int version;
        read(param, "version", version);
        if (version != 1)
        {
          QDPIO::cerr << "QTOP_NAIVE_SPLIT: Param version " << version << " unsupported" << std::endl;
          QDP_abort(1);
        }
        if (param.count("GaugeState") != 0)
          cgs = readXMLGroup(param, "GaugeState", "Name");
        else
          cgs = CreateGaugeStateEnv::nullXMLGroup();
        read(param, "k5", k5);

        XMLReader named(top, "NamedObject");
        read(named, "gauge_id", gauge_id);
      }
      catch (const std::string& e)
      {
        QDPIO::cerr << "QTOP_NAIVE_SPLIT: caught exception reading XML: " << e << std::endl;
        QDP_abort(1);
      }
    }

    class InlineMeas : public AbsInlineMeasurement
    {
    public:
      explicit InlineMeas(const Params& p) : params(p) {}
      ~InlineMeas() {}

      unsigned long getFrequency(void) const { return params.frequency; }

      void operator()(unsigned long update_no, XMLWriter& xml_out)
      {
        START_CODE();

        const multi1d<LatticeColorMatrix>& u =
          TheNamedObjMap::Instance().getData< multi1d<LatticeColorMatrix> >(params.gauge_id);

        push(xml_out, "QTop");
        write(xml_out, "update_no", update_no);
        write(xml_out, "k5", params.k5);

        Double qtop;
        qtop_naive_split(u, params.k5, qtop);

        write(xml_out, "qtop", qtop);
        pop(xml_out);

        END_CODE();
      }

    private:
      Params params;
    };

    namespace
    {
      AbsInlineMeasurement* createMeasurement(XMLReader& xml_in, const std::string& path)
      {
        return new InlineMeas(Params(xml_in, path));
      }

      bool registered = false;
    }

    //! Register the measurement. Only the factory entry: the gauge-state factories it reads
    //! from are registered by the driver (InlineAggregateEnv::registerAll).
    bool registerAll()
    {
      if (!registered)
      {
        registered = TheInlineMeasurementFactory::Instance().registerObject(
          std::string("QTOP_NAIVE_SPLIT"), createMeasurement);
      }
      return registered;
    }
  }
}

namespace
{
  const bool qtop_naive_split_registered = Chroma::InlineQTopSplitEnv::registerAll();
}
